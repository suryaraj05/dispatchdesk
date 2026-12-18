"""Phase 1 verification.

Runs against a REAL legacy ERP (uvicorn subprocess on a free port with a temp SQLite file),
a REAL SQLite HITL store, and the real adapter/policy code. No mocks of business logic.
"""
from __future__ import annotations

import asyncio
import time
from datetime import date, timedelta

import httpx
import pytest
from fastapi import FastAPI, Request
from pydantic import ValidationError

from core.adapter import (
    ERPClient,
    NormalizedStatus,
    UpstreamOutageError,
    normalize_phone,
    normalize_status,
    parse_money_inr,
)
from core.hitl import HitlStore, WebhookDispatcher
from core.policy import (
    CallerSession,
    DispatchToolbox,
    EscalateHumanInput,
    LookupOrderInput,
    RequestCreditInput,
    RescheduleSlotInput,
    check_credit_cap,
    check_locked_status,
    check_verification,
)

from testsupport import erp_get, erp_post, raw_order, set_chaos, warm_erp

FUTURE = date.today() + timedelta(days=3)


# --------------------------------------------------------------------------- fixtures
#  `erp_url` (real uvicorn ERP subprocess) and the autouse `clean_chaos` fixture live in testsupport.py.

@pytest.fixture
async def erp(erp_url):
    client = ERPClient(erp_url, timeout=2.0, max_retries=2, backoff_base=0.01)
    yield client
    await client.aclose()


@pytest.fixture
def hitl(tmp_path):
    # url="" explicitly disables any HITL_WEBHOOK_URL from the environment
    return HitlStore(tmp_path / "hitl.db", dispatcher=WebhookDispatcher(url=""))


@pytest.fixture
def tools(erp, hitl):
    return DispatchToolbox(erp, hitl)


# --------------------------------------------------------------------------- legacy ERP
def test_erp_seeds_25_rows_and_flagship(erp_url):
    flagship = raw_order(erp_url, "ORD-8841")
    assert flagship["cust_phone"] == "+91 98765-43210"
    assert flagship["status_cd"] == "DELV_FAIL_NO_ACC"
    assert flagship["order_val"] == "₹6,400"
    ids = {f"ORD-{n}" for n in range(8841, 8866)}
    assert len(ids) == 25
    for oid in ids:
        assert erp_get(f"{erp_url}/shipments/by-order/{oid}").status_code == 200
    assert erp_get(f"{erp_url}/shipments/by-order/ORD-9999").status_code == 404


def test_erp_data_is_actually_dirty(erp_url):
    phones = {raw_order(erp_url, f"ORD-{n}")["cust_phone"] for n in range(8841, 8866)}
    assert len(phones) == 25
    assert len({p for p in phones if p.startswith("+91")}) > 5
    assert any(p.startswith("0") and p.isdigit() for p in phones)
    assert any(" " in p for p in phones) and any("-" in p for p in phones)
    statuses = {raw_order(erp_url, f"ORD-{n}")["status_cd"] for n in range(8841, 8866)}
    assert {"IN_TRNS", "HOLD_COD", "DELV_FAIL_NO_ACC", "OUT_FOR_DELIVERY", "DELV_OK"} <= statuses


def test_chaos_controls_runtime(erp_url):
    assert erp_get(f"{erp_url}/chaos").json()["chaos_503_rate"] == 0.0
    set_chaos(erp_url, chaos_503_rate=1.0)
    assert erp_get(f"{erp_url}/shipments/by-order/ORD-8841").status_code == 503
    assert erp_get(f"{erp_url}/chaos").status_code == 200  # control plane is exempt
    set_chaos(erp_url, chaos_503_rate=0.0, chaos_delay_ms=300)
    t0 = time.perf_counter()
    assert erp_get(f"{erp_url}/shipments/by-order/ORD-8841").status_code == 200
    assert time.perf_counter() - t0 >= 0.3
    assert erp_post(f"{erp_url}/chaos", json={"chaos_503_rate": 2}).status_code == 422


# --------------------------------------------------------------------------- phone normalization / matching
@pytest.mark.parametrize(
    "raw",
    ["+91 98765-43210", "09876543210", "9876543210", "98765 43210", "+91-9876-543-210", "(+91) 98765 43210", " 91 9876543210 "],
)
def test_normalize_phone_dirty_formats(raw):
    assert normalize_phone(raw) == "9876543210"


@pytest.mark.parametrize("raw", [None, "", "12345", "abc"])
def test_normalize_phone_rejects_short(raw):
    assert normalize_phone(raw) is None


@pytest.mark.parametrize("query", ["9876543210", "+91 98765-43210", "09876543210", "98765-43210"])
async def test_phone_matching_across_dirty_erp_records(erp, query):
    found = await erp.find_shipments_by_phone(query)
    # ERP stores this customer's number as "+91 98765-43210", "9876543210" and "+91 9876 543 210"
    assert {s.order_id for s in found} == {"ORD-8841", "ORD-8852", "ORD-8858"}
    assert all(s.phone == "9876543210" for s in found)
    # near-identical number of a different customer (…43211) must not leak in
    assert "ORD-8857" not in {s.order_id for s in found}


# --------------------------------------------------------------------------- status / money translation
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("IN_TRNS", NormalizedStatus.IN_TRNS),
        ("in_trns ", NormalizedStatus.IN_TRNS),
        ("HOLD_COD", NormalizedStatus.HOLD_COD),
        ("DELV_FAIL_NO_ACC", NormalizedStatus.DELV_FAIL_NO_ACC),
        ("out-for-delivery", NormalizedStatus.OUT_FOR_DELIVERY),
        ("DELV_OK", NormalizedStatus.DELV_OK),
        ("RTO_INIT", NormalizedStatus.UNKNOWN),
        ("", NormalizedStatus.UNKNOWN),
        (None, NormalizedStatus.UNKNOWN),
    ],
)
def test_status_normalization(raw, expected):
    assert normalize_status(raw) is expected


@pytest.mark.parametrize(
    "raw,expected",
    [("₹6,400", 6400), ("₹ 11,800", 11800), ("1,02,300", 102300), ("INR 15,900", 15900), ("24500.00", 24500)],
)
def test_money_parsing(raw, expected):
    assert parse_money_inr(raw) == expected


async def test_status_translation_end_to_end(erp):
    s = await erp.get_shipment("ord-8841 ")
    assert s.status is NormalizedStatus.DELV_FAIL_NO_ACC
    assert s.order_value_inr == 6400
    assert "could not access" in s.status_summary
    assert (await erp.get_shipment("ORD-8854")).status is NormalizedStatus.IN_TRNS  # dirty "in_trns "
    assert (await erp.get_shipment("ORD-8865")).status is NormalizedStatus.UNKNOWN
    assert await erp.get_shipment("ORD-0000") is None


# --------------------------------------------------------------------------- pure policy rules
def test_rule1_verification_gate_pure():
    assert not check_verification(CallerSession()).allowed
    assert check_verification(CallerSession()).code == "POLICY_BLOCKED_UNVERIFIED"
    assert check_verification(CallerSession(verified_phone="+91 98765-43210")).allowed
    assert check_verification(CallerSession(verified_order_id=" ord-8841")).allowed
    with pytest.raises(ValidationError):
        CallerSession(verified_phone="123")


@pytest.mark.parametrize("amount,allowed", [(1, True), (2000, True), (2001, False), (6400, False)])
def test_rule2_credit_cap_pure(amount, allowed):
    d = check_credit_cap(amount)
    assert d.allowed is allowed
    if not allowed:
        assert d.code == "POLICY_BLOCKED_CREDIT_CAP" and d.requires_hitl is True


def test_rule2_cumulative_credit_cap_pure():
    d = check_credit_cap(1500, already_credited_inr=1000)
    assert not d.allowed and d.code == "POLICY_BLOCKED_CREDIT_CAP" and d.requires_hitl
    assert check_credit_cap(1000, already_credited_inr=1000).allowed


@pytest.mark.parametrize(
    "status,allowed",
    [
        (NormalizedStatus.IN_TRNS, True),
        (NormalizedStatus.HOLD_COD, True),
        (NormalizedStatus.DELV_FAIL_NO_ACC, True),
        (NormalizedStatus.OUT_FOR_DELIVERY, False),
        (NormalizedStatus.DELV_OK, False),
        (NormalizedStatus.UNKNOWN, False),
    ],
)
def test_rule3_locked_status_pure(status, allowed):
    d = check_locked_status(status)
    assert d.allowed is allowed
    if status in (NormalizedStatus.OUT_FOR_DELIVERY, NormalizedStatus.DELV_OK):
        assert d.code == "POLICY_BLOCKED_LOCKED_STATUS"


def test_tool_contracts_are_strict():
    with pytest.raises(ValidationError):
        LookupOrderInput()
    with pytest.raises(ValidationError):
        LookupOrderInput(order_id="8841")
    with pytest.raises(ValidationError):
        RequestCreditInput(order_id="ORD-8841", amount_inr=-5, reason="oops")
    with pytest.raises(ValidationError):
        RequestCreditInput(order_id="ORD-8841", amount_inr=100, reason="ok", bypass_policy=True)
    with pytest.raises(ValidationError):
        RescheduleSlotInput(order_id="ORD-8841", new_date=date.today() - timedelta(days=1), window="09-12")
    with pytest.raises(ValidationError):
        RescheduleSlotInput(order_id="ORD-8841", new_date=FUTURE, window="midnight")
    assert LookupOrderInput(order_id=" ord-8841 ").order_id == "ORD-8841"


# --------------------------------------------------------------------------- policy gate through the real ERP
async def test_rule1_unverified_lookup_blocked_before_touching_erp(tools, erp_url):
    out = await tools.lookup_order(CallerSession(), LookupOrderInput(order_id="ORD-8841"))
    assert not out.decision.allowed and out.decision.code == "POLICY_BLOCKED_UNVERIFIED"
    assert out.orders == []
    assert erp_get(f"{erp_url}/chaos").json()["requests_seen"] == 0  # ERP never called


async def test_rule1_verified_lookup_and_cross_customer_blocked(tools):
    v = await tools.verify_caller(phone="098765 43210")
    assert v.decision.allowed and v.session.verified_phone == "9876543210"

    ok = await tools.lookup_order(v.session, LookupOrderInput(order_id="ORD-8841"))
    assert ok.decision.allowed and ok.orders[0].order_value_inr == 6400
    assert ok.orders[0].phone_masked == "******3210"

    by_phone = await tools.lookup_order(v.session, LookupOrderInput(phone="+91 98765-43210"))
    assert {o.order_id for o in by_phone.orders} == {"ORD-8841", "ORD-8852", "ORD-8858"}

    other = await tools.lookup_order(v.session, LookupOrderInput(order_id="ORD-8857"))  # someone else's order
    assert not other.decision.allowed and other.decision.code == "POLICY_BLOCKED_UNVERIFIED"
    assert other.orders == []

    other_phone = await tools.lookup_order(v.session, LookupOrderInput(phone="098765 43211"))
    assert other_phone.decision.code == "POLICY_BLOCKED_UNVERIFIED"


async def test_verify_caller_requires_matching_pair(tools):
    assert not (await tools.verify_caller(phone="9876543210", order_id="ORD-8857")).decision.allowed
    assert not (await tools.verify_caller(order_id="ORD-0000")).decision.allowed
    assert not (await tools.verify_caller(phone="11111 11111")).decision.allowed
    assert not (await tools.verify_caller()).decision.allowed
    good = await tools.verify_caller(phone="9876543210", order_id="ord-8841")
    assert good.decision.allowed and good.session.verified_order_id == "ORD-8841"


async def test_order_id_only_session_cannot_read_other_orders(tools):
    s = (await tools.verify_caller(order_id="ORD-8857")).session
    assert (await tools.lookup_order(s, LookupOrderInput(order_id="ORD-8857"))).decision.allowed
    assert not (await tools.lookup_order(s, LookupOrderInput(order_id="ORD-8841"))).decision.allowed
    assert not (await tools.lookup_order(s, LookupOrderInput(phone="098765 43211"))).decision.allowed


async def test_rule2_credit_over_cap_blocked_with_hitl_and_erp_unchanged(tools, hitl, erp_url):
    session = CallerSession(verified_phone="9876543210")
    out = await tools.request_credit(session, RequestCreditInput(order_id="ORD-8841", amount_inr=2500, reason="missed delivery"))
    assert not out.decision.allowed
    assert out.decision.code == "POLICY_BLOCKED_CREDIT_CAP" and out.decision.requires_hitl
    assert raw_order(erp_url, "ORD-8841")["credit_inr"] == 0
    ticket = hitl.get_ticket(out.ticket_id)
    assert ticket.reason_code == "POLICY_BLOCKED_CREDIT_CAP" and ticket.order_id == "ORD-8841"
    assert ticket.status == "OPEN" and ticket.context["requested_inr"] == 2500


async def test_rule2_credit_within_cap_and_cumulative_limit(tools, hitl, erp_url):
    session = CallerSession(verified_phone="09820011224")  # owns ORD-8842
    ok = await tools.request_credit(session, RequestCreditInput(order_id="ORD-8842", amount_inr=2000, reason="late delivery"))
    assert ok.decision.allowed and ok.total_credit_issued_inr == 2000 and ok.ticket_id is None
    assert raw_order(erp_url, "ORD-8842")["credit_inr"] == 2000
    again = await tools.request_credit(session, RequestCreditInput(order_id="ORD-8842", amount_inr=1, reason="one more"))
    assert again.decision.code == "POLICY_BLOCKED_CREDIT_CAP" and again.ticket_id
    assert raw_order(erp_url, "ORD-8842")["credit_inr"] == 2000

    pre_credited = CallerSession(verified_order_id="ORD-8855")  # ERP already holds INR 1000
    blocked = await tools.request_credit(pre_credited, RequestCreditInput(order_id="ORD-8855", amount_inr=1500, reason="damaged goods"))
    assert blocked.decision.code == "POLICY_BLOCKED_CREDIT_CAP"
    assert raw_order(erp_url, "ORD-8855")["credit_inr"] == 1000


async def test_credit_unverified_or_foreign_order_blocked(tools, erp_url):
    out = await tools.request_credit(CallerSession(), RequestCreditInput(order_id="ORD-8849", amount_inr=100, reason="test"))
    assert out.decision.code == "POLICY_BLOCKED_UNVERIFIED"
    out = await tools.request_credit(
        CallerSession(verified_phone="9876543210"), RequestCreditInput(order_id="ORD-8849", amount_inr=100, reason="test")
    )
    assert out.decision.code == "POLICY_BLOCKED_UNVERIFIED"
    assert raw_order(erp_url, "ORD-8849")["credit_inr"] == 0


@pytest.mark.parametrize(
    "order_id,phone",
    [("ORD-8844", "+91 99110 55667"), ("ORD-8845", "9911055668"), ("ORD-8858", "9876543210")],
)
async def test_rule3_locked_status_blocks_reschedule(tools, erp_url, order_id, phone):
    before = raw_order(erp_url, order_id)
    out = await tools.reschedule_slot(
        CallerSession(verified_phone=phone),
        RescheduleSlotInput(order_id=order_id, new_date=FUTURE, window="15-18", new_address="12 New Street, Delhi"),
    )
    assert not out.decision.allowed and out.decision.code == "POLICY_BLOCKED_LOCKED_STATUS"
    after = raw_order(erp_url, order_id)
    assert (after["slot"], after["del_addr"]) == (before["slot"], before["del_addr"])  # ERP untouched


async def test_unknown_status_fails_closed(tools, hitl, erp_url):
    before = raw_order(erp_url, "ORD-8865")
    out = await tools.reschedule_slot(
        CallerSession(verified_order_id="ORD-8865"), RescheduleSlotInput(order_id="ORD-8865", new_date=FUTURE, window="09-12")
    )
    assert out.decision.code == "POLICY_BLOCKED_UNKNOWN_STATUS" and out.ticket_id
    assert raw_order(erp_url, "ORD-8865")["slot"] == before["slot"]


async def test_reschedule_allowed_when_not_locked(tools, erp_url):
    out = await tools.reschedule_slot(
        CallerSession(verified_phone="+91 98765-43210"),
        RescheduleSlotInput(order_id="ORD-8841", new_date=FUTURE, window="09-12", new_address="Gate 2, Plot 14, IMT Manesar"),
    )
    assert out.decision.allowed and out.order.slot == f"{FUTURE.isoformat()} 09-12"
    after = raw_order(erp_url, "ORD-8841")
    assert after["slot"] == f"{FUTURE.isoformat()} 09-12" and after["del_addr"] == "Gate 2, Plot 14, IMT Manesar"


async def test_credit_is_idempotent_across_retries(erp, erp_url):
    await erp.add_credit("ORD-8848", 500, "goodwill", idempotency_key="same-key")
    await erp.add_credit("ORD-8848", 500, "goodwill", idempotency_key="same-key")
    assert raw_order(erp_url, "ORD-8848")["credit_inr"] == 500


async def test_escalate_human_tool(tools, hitl):
    out = await tools.escalate_human(
        CallerSession(verified_phone="9876543210"),
        EscalateHumanInput(reason="Caller is angry about repeated failed delivery", order_id="ORD-8841", priority="HIGH"),
    )
    t = hitl.get_ticket(out.ticket_id)
    assert out.decision.allowed and t.priority == "HIGH" and t.caller_phone == "9876543210"


# --------------------------------------------------------------------------- chaos: retries, exhaustion, HITL
async def test_retry_recovers_from_transient_503(erp_url):
    warm_erp(erp_url)
    set_chaos(erp_url, chaos_503_rate=1.0)
    client = ERPClient(erp_url, timeout=2.0, max_retries=2, backoff_base=0.4)  # waits 0.4s before retry 1

    async def heal():
        await asyncio.sleep(0.1)
        await asyncio.to_thread(set_chaos, erp_url, chaos_503_rate=0.0)

    try:
        healer = asyncio.create_task(heal())
        s = await client.get_shipment("ORD-8841")
        await healer
    finally:
        await client.aclose()
    assert s.order_id == "ORD-8841"
    state = erp_get(f"{erp_url}/chaos").json()
    assert state["injected_503s"] == 1 and state["requests_seen"] == 2


async def test_503_retry_exhaustion_raises_typed_error(erp, erp_url):
    set_chaos(erp_url, chaos_503_rate=1.0)
    with pytest.raises(UpstreamOutageError) as ei:
        await erp.get_shipment("ORD-8841")
    assert ei.value.attempts == 3 and ei.value.last_error == "HTTP 503" and ei.value.operation == "get_shipment"
    state = erp_get(f"{erp_url}/chaos").json()
    assert state["injected_503s"] == 3  # 1 try + exactly 2 retries


async def test_timeout_retry_exhaustion(erp_url):
    set_chaos(erp_url, chaos_delay_ms=800)
    client = ERPClient(erp_url, timeout=0.2, max_retries=2, backoff_base=0.01)
    try:
        with pytest.raises(UpstreamOutageError) as ei:
            await client.find_shipments_by_phone("9876543210")
    finally:
        await client.aclose()
    assert ei.value.attempts == 3 and ei.value.last_error == "timeout"


async def test_503_exhaustion_creates_hitl_ticket(tools, hitl, erp_url):
    set_chaos(erp_url, chaos_503_rate=1.0)
    out = await tools.lookup_order(CallerSession(verified_phone="9876543210"), LookupOrderInput(order_id="ORD-8841"))
    assert not out.decision.allowed
    assert out.decision.code == "UPSTREAM_OUTAGE" and out.decision.requires_hitl
    assert out.orders == []

    tickets = hitl.list_tickets("OPEN")
    assert [t.ticket_id for t in tickets] == [out.ticket_id]
    t = tickets[0]
    assert t.reason_code == "UPSTREAM_OUTAGE" and t.priority == "HIGH"
    assert t.order_id == "ORD-8841" and t.caller_phone == "9876543210"
    assert t.context == {
        "operation": "get_shipment", "attempts": 3, "last_error": "HTTP 503",
        "failed_endpoint": "GET /shipments/by-order/ORD-8841",
    }


async def test_outage_during_write_creates_ticket_and_applies_nothing(tools, hitl, erp_url):
    set_chaos(erp_url, chaos_503_rate=1.0)
    before = raw_order_when_up(erp_url)
    out = await tools.request_credit(
        CallerSession(verified_phone="9876543210"), RequestCreditInput(order_id="ORD-8852", amount_inr=100, reason="delay")
    )
    assert out.decision.code == "UPSTREAM_OUTAGE" and out.ticket_id and out.credit_applied_inr == 0
    set_chaos(erp_url, chaos_503_rate=0.0)
    assert raw_order(erp_url, "ORD-8852")["credit_inr"] == before


def raw_order_when_up(erp_url: str) -> int:
    set_chaos(erp_url, chaos_503_rate=0.0)
    credit = raw_order(erp_url, "ORD-8852")["credit_inr"]
    set_chaos(erp_url, chaos_503_rate=1.0)
    return credit


# --------------------------------------------------------------------------- HITL store + webhook
def test_hitl_store_roundtrip(hitl):
    t = hitl.create_ticket(reason_code="X", summary="s", priority="LOW", order_id="ORD-1000", context={"a": 1})
    assert t.ticket_id.startswith("HITL-") and t.webhook_status == "NOT_CONFIGURED"
    assert hitl.get_ticket(t.ticket_id) == t
    assert hitl.get_ticket("HITL-NOPE") is None
    assert hitl.resolve_ticket(t.ticket_id) is True and hitl.resolve_ticket(t.ticket_id) is False
    assert hitl.list_tickets("OPEN") == [] and len(hitl.list_tickets("RESOLVED")) == 1


def _receiver():
    app, got = FastAPI(), []

    @app.post("/{path:path}")
    async def hook(path: str, request: Request):
        got.append((path, await request.json()))
        return {"ok": True}

    return app, got


async def test_webhook_slack_and_discord_payloads(tmp_path):
    app, got = _receiver()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as c:
        for url in ("http://hooks.local/services/T0/B0/XYZ", "http://hooks.local/discord/api/webhooks/1/tok"):
            store = HitlStore(tmp_path / f"{abs(hash(url))}.db", dispatcher=WebhookDispatcher(url, client=c))
            t = await store.escalate(reason_code="UPSTREAM_OUTAGE", summary="ERP down", priority="HIGH",
                                     order_id="ORD-8841", caller_phone="9876543210")
            assert t.webhook_status == "SENT" and store.get_ticket(t.ticket_id).webhook_status == "SENT"
    slack_body, discord_body = got[0][1], got[1][1]
    assert "text" in slack_body and "content" not in slack_body
    assert "content" in discord_body and "text" not in discord_body
    assert "ORD-8841" in slack_body["text"] and "******3210" in slack_body["text"] and "9876543210" not in slack_body["text"]


async def test_webhook_failure_never_blocks_escalation(tmp_path):
    store = HitlStore(tmp_path / "h.db", dispatcher=WebhookDispatcher("http://127.0.0.1:1/hook", timeout=1))
    t = await store.escalate(reason_code="X", summary="still persisted")
    assert t.webhook_status.startswith("FAILED:")
    assert store.get_ticket(t.ticket_id).summary == "still persisted"
