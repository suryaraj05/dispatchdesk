"""Phase 2 integration: real Mnemo + real VoxGraph code + real legacy ERP + real telemetry/HITL stores.

The ONLY test double is the language model itself (`ScriptedLLM` / `FixedLLM` / `BrokenLLM`): there is
no model server in CI. `ScriptedLLM` reads the very prompt a real model would receive and can only act
on what is in it, so these tests prove that recalled Mnemo context actually reaches the model and that
policy / ERP / memory / telemetry behave correctly around it. TTFT is therefore NOT asserted for the
doubles (they report None); it is measured and asserted against VoxGraph's real Ollama streaming client
talking to a local protocol-compatible server (`test_voxgraph_llm_measures_real_ttft`).
"""
from __future__ import annotations

import asyncio
import httpx
import json
import re
import socket
import threading
import time
from dataclasses import dataclass
from datetime import date, timedelta
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from testsupport import BrokenLLM, FixedLLM, Rig, ScriptedLLM, drain, erp_get, make_rig, raw_order, set_chaos
from core import telemetry, voice_gateway
from core.adapter import ERPClient
from core.hitl import HitlStore, WebhookDispatcher
from core.llm import LLMResult, VoxGraphLLM, ensure_voxgraph_importable
from core.memory import CallerMemory, SessionFacts, extract_frustration, extract_gate, extract_time_pref
from core.orchestrator import (
    DispatchOrchestrator, extract_order_id, normalize_spoken_order_ids, parse_llm_output, wants_human,
)
from core.policy import DispatchToolbox
from core.telemetry import EventBus, TelemetryStore, TurnRecord

PHONE = "+91 98765-43210"  # owns ORD-8841 / 8852 / 8858 in different dirty formats
PHONE_ALT_FORMAT = "09876543210"
OTHER_PHONE = "09820011224"  # owns ORD-8842 only

SESSION1_UTTERANCE = (
    "Hello, I'm calling about ORD-8841. The delivery failed, this is the second time and I'm really "
    "frustrated. Please deliver to Gate 2, after 6 PM. What's the status?"
)




@pytest.fixture
async def rig(erp_url, tmp_path):
    r = make_rig(erp_url, tmp_path)
    yield r
    await r.erp.aclose()
    r.memory.close()


@pytest.fixture
async def seeded(rig):
    """Session 1 already happened: caller set Gate 2 / after 6 PM on ORD-8841 and hung up."""
    s1 = await rig.orch.start_session(PHONE)
    await rig.orch.handle_turn(s1, SESSION1_UTTERANCE)
    await rig.orch.close_session(s1)
    return rig



# =========================================================================== the 2-session caller flow
async def test_two_session_flow_mnemo_recall_then_erp(rig, erp_url):
    sub = rig.bus.subscribe()

    # ---- Session 1: caller states the order and sets a delivery preference -------------------------
    s1 = await rig.orch.start_session(PHONE)
    assert s1.caller.verified_phone == "9876543210"  # caller-ID verified against the ERP
    assert s1.recalled.facts == []  # first ever call: nothing to recall
    r1 = await rig.orch.handle_turn(s1, SESSION1_UTTERANCE)
    assert r1.turn.path == "llm"
    assert [(c.tool, c.allowed) for c in r1.turn.tool_calls] == [("lookup_order", True)]
    assert "could not access the delivery premises" in r1.reply  # real ERP status, translated
    summary = await rig.orch.close_session(s1)

    assert "order:ORD-8841.gate_preference = Gate 2" in summary.written
    assert "order:ORD-8841.delivery_time_preference = after 6 PM" in summary.written
    assert any(w.startswith("caller:9876543210.prior_frustration") for w in summary.written)
    # read back through Mnemo's own public tier API
    fact = rig.memory.mnemo.semantic.get_fact("order:ORD-8841", "gate_preference")
    assert fact is not None and fact.value == "Gate 2"
    assert rig.memory.mnemo.semantic.get_fact("caller:9876543210", "last_order_id").value == "ORD-8841"

    # ---- Session 2: same number (different format), NO order id spoken -----------------------------
    s2 = await rig.orch.start_session(PHONE_ALT_FORMAT)
    assert s2.phone == s1.phone
    assert s2.recalled.get("order:ORD-8841", "gate_preference") == "Gate 2"
    assert s2.recalled.get("order:ORD-8841", "delivery_time_preference") == "after 6 PM"
    assert s2.recalled.last_order_id == "ORD-8841"
    assert s2.recalled.get_any("prior_frustration")
    assert s2.recalled.recent_utterances and "Gate 2" in s2.recalled.recent_utterances[0]

    assert extract_order_id("Any update?") is None
    erp_before = rig.requests_seen()
    r2 = await rig.orch.handle_turn(s2, "Any update?")
    assert rig.requests_seen() - erp_before == 1  # exactly one real hit on legacy_erp: the lookup

    # the model could only have asked for ORD-8841 because the recalled memory was in its prompt
    system_prompt = rig.llm.calls[-2][0]
    assert "ACTIVE ORDER: ORD-8841" in system_prompt
    assert "order:ORD-8841.gate_preference = Gate 2" in system_prompt
    call = r2.turn.tool_calls[0]
    assert (call.tool, call.args, call.allowed, call.code) == ("lookup_order", {"order_id": "ORD-8841"}, True, "POLICY_OK")
    assert "could not access the delivery premises" in r2.reply and "Gate 2" in r2.reply and "after 6 PM" in r2.reply

    # persisted telemetry row (real timings; stages that did not run are NULL, never 0)
    row = rig.store.get_turns(s2.session_id)[0]
    assert row.id is not None and row.turn_index == 1 and row.path == "llm"
    assert row.mnemo_recall_ms is not None and row.mnemo_recall_ms > 0  # session-start recall, billed to turn 1
    assert row.erp_ms is not None and row.erp_ms > 0
    assert row.stt_ms is None and row.tts_ttfa_ms is None and row.llm_ttft_ms is None  # text turn + double model
    assert row.policy_status == "ALLOWED"
    assert "order:ORD-8841.gate_preference = Gate 2" in row.recalled_facts
    assert row.tool_calls[0].erp_ms and row.tool_calls[0].erp_ms > 0
    assert row.phone_masked == "******3210"
    assert rig.hitl.list_tickets() == []
    await rig.orch.close_session(s2)

    # operator feed saw the whole story
    types = [e.type for e in drain(sub)]
    assert types.count("session.started") == 2 and types.count("turn") == 2 and types.count("session.closed") == 2

    # a different caller recalls nothing and the model is not handed ORD-8841
    s3 = await rig.orch.start_session(OTHER_PHONE)
    assert s3.recalled.facts == []
    r3 = await rig.orch.handle_turn(s3, "Any update?")
    assert r3.turn.tool_calls == [] and r3.reply == "Which order are you asking about?"
    assert "ORD-8841" not in rig.llm.calls[-1][0]


# =========================================================================== deterministic fast paths
@pytest.mark.parametrize(
    "text",
    ["I want to talk to a human", "get me a supervisor", "Agent", "Can I speak to an agent please", "transfer me to a representative"],
)
async def test_human_handoff_fast_path_skips_llm_and_erp(seeded, text):
    rig = seeded
    s = await rig.orch.start_session(PHONE)
    erp_before, llm_calls = rig.requests_seen(), len(rig.llm.calls)
    r = await rig.orch.handle_turn(s, text)
    assert r.turn.path == "human_handoff" and r.handoff
    assert len(rig.llm.calls) == llm_calls and rig.requests_seen() == erp_before
    assert r.turn.llm_ttft_ms is None and r.turn.tool_calls == []
    (ticket,) = rig.hitl.list_tickets("OPEN")
    assert ticket.reason_code == "CALLER_REQUESTED_HUMAN" and ticket.ticket_id in r.reply
    assert ticket.context["last_utterance"] == text
    assert "order:ORD-8841.gate_preference = Gate 2" in ticket.context["recalled_facts"]
    assert ticket.order_id == "ORD-8841" and ticket.caller_phone == "9876543210"
    # once handed off, further chatter does not restart the agent
    again = await rig.orch.handle_turn(s, "hello?")
    assert again.turn.path == "handoff_hold" and len(rig.llm.calls) == llm_calls


def test_handoff_and_order_id_matchers():
    for yes in ("talk to a human", "I need a SUPERVISOR now", "agent", "let me speak with an agent", "connect me to someone"):
        assert wants_human(yes), yes
    for no in ("the delivery agent never came", "any update?", "my order is late", "status of ORD-8841"):
        assert not wants_human(no), no
    assert extract_order_id("it's ORD-8841 please") == "ORD-8841"
    assert extract_order_id("order ord 8841") == "ORD-8841"
    assert extract_order_id("ORD-12 or 8841") is None
    assert extract_order_id("hello") is None


def test_spoken_order_id_normalizer_rewrites_the_forms_deepgram_emits():
    assert normalize_spoken_order_ids("what's the status of order 8841") == "what's the status of ORD-8841"
    assert normalize_spoken_order_ids("What is the status of order in 8841?") == "What is the status of ORD-8841?"
    assert normalize_spoken_order_ids("check ORD 8841 please") == "check ORD-8841 please"
    heard = normalize_spoken_order_ids("What's the status of order 8800 and 41?")
    assert heard == "What's the status of ORD-8841?"
    assert extract_order_id(heard) == "ORD-8841"


def test_spoken_order_id_normalizer_leaves_two_real_orders_and_plain_text_alone():
    two = "credit order 8841 and 8852"
    assert normalize_spoken_order_ids(two) == two
    assert normalize_spoken_order_ids("deliver after 6 PM at gate 2") == "deliver after 6 PM at gate 2"
    assert normalize_spoken_order_ids("it's already ORD-8841") == "it's already ORD-8841"


async def test_voxgraph_smalltalk_intent_runs_before_llm(rig):
    """Real `voxgraph.voice.intents.try_direct_voice_reply` answers greetings without the LLM or ERP."""
    s = await rig.orch.start_session(PHONE)
    erp_before = rig.requests_seen()
    r = await rig.orch.handle_turn(s, "Hello")
    assert r.turn.path == "smalltalk" and r.reply == "Hi. How can I help?"
    assert rig.llm.calls == [] and rig.requests_seen() == erp_before
    # logistics wording must NOT be swallowed by VoxGraph's generic "what's up" rule
    r = await rig.orch.handle_turn(s, "what's up with my order")
    assert r.turn.path == "llm"


# =========================================================================== policy through the orchestrator
async def test_credit_over_cap_blocked_ticketed_and_broadcast(rig, erp_url):
    sub = rig.bus.subscribe()
    s = await rig.orch.start_session(PHONE)
    r = await rig.orch.handle_turn(s, "Please give me a 5000 rupee credit for ORD-8841")
    call = r.turn.tool_calls[0]
    assert (call.tool, call.allowed, call.code) == ("request_credit", False, "POLICY_BLOCKED_CREDIT_CAP")
    assert raw_order(erp_url, "ORD-8841")["credit_inr"] == 0  # ERP write never executed
    assert r.turn.policy_status == "POLICY_BLOCKED_CREDIT_CAP"
    assert "autonomous cap" in r.reply and call.ticket_id in r.reply  # structured reason reached the voice reply
    (ticket,) = rig.hitl.list_tickets("OPEN")
    assert ticket.reason_code == "POLICY_BLOCKED_CREDIT_CAP" and ticket.ticket_id == call.ticket_id
    assert ticket.context["last_utterance"].startswith("Please give me a 5000")
    assert ticket.context["session_id"] == s.session_id and ticket.context["requested_inr"] == 5000
    events = drain(sub)
    blocked = [e for e in events if e.type == "policy.blocked"]
    assert len(blocked) == 1 and blocked[0].data["code"] == "POLICY_BLOCKED_CREDIT_CAP" and blocked[0].data["requires_hitl"]
    assert any(e.type == "hitl.ticket" and e.data["ticket_id"] == ticket.ticket_id for e in events)
    assert rig.store.get_turns(s.session_id)[0].policy_status == "POLICY_BLOCKED_CREDIT_CAP"


async def test_locked_status_blocked_without_ticket(rig, erp_url):
    sub = rig.bus.subscribe()
    before = raw_order(erp_url, "ORD-8858")
    s = await rig.orch.start_session(PHONE)
    r = await rig.orch.handle_turn(s, "Please reschedule ORD-8858 for tomorrow")
    assert r.turn.tool_calls[0].code == "POLICY_BLOCKED_LOCKED_STATUS"
    assert raw_order(erp_url, "ORD-8858")["slot"] == before["slot"]
    assert rig.hitl.list_tickets() == []  # requires_hitl is False for this rule
    assert [e.data["code"] for e in drain(sub) if e.type == "policy.blocked"] == ["POLICY_BLOCKED_LOCKED_STATUS"]


async def test_other_customers_order_is_unverified_even_with_order_id(rig, erp_url):
    s = await rig.orch.start_session(OTHER_PHONE)  # verified as the owner of ORD-8842 only
    r = await rig.orch.handle_turn(s, "Give me a 100 rupee credit on ORD-8841")
    assert s.caller.verified_order_id is None
    assert r.turn.tool_calls[0].code == "POLICY_BLOCKED_UNVERIFIED"
    assert raw_order(erp_url, "ORD-8841")["credit_inr"] == 0


async def test_credit_within_cap_is_applied(rig, erp_url):
    s = await rig.orch.start_session(PHONE)
    r = await rig.orch.handle_turn(s, "Give me a 500 rupee credit on ORD-8852")
    assert r.turn.policy_status == "ALLOWED" and r.turn.tool_calls[0].allowed
    assert raw_order(erp_url, "ORD-8852")["credit_inr"] == 500


async def test_model_cannot_bypass_gate_with_bad_or_unknown_tools(erp_url, tmp_path):
    llm = FixedLLM(
        '{"tool": "request_credit", "args": {"order_id": "ORD-8841", "amount_inr": -5, "reason": "x"}}',
        '```json\n{"tool": "drop_database", "args": {}}\n```',
        'Sure.\n{"reply": "Sorry, I could not do that."}',
    )
    r = make_rig(erp_url, tmp_path, llm)
    try:
        s = await r.orch.start_session(PHONE)
        before = r.requests_seen()
        res = await r.orch.handle_turn(s, "give me a free refund")
        assert [c.error for c in res.turn.tool_calls] == ["invalid arguments", "unknown tool"]
        assert res.reply == "Sorry, I could not do that." and r.requests_seen() == before
    finally:
        await r.erp.aclose()
        r.memory.close()


async def test_tool_loop_budget_exhaustion_hands_off(erp_url, tmp_path):
    llm = FixedLLM('{"tool": "lookup_order", "args": {"order_id": "ORD-8841"}}')  # never speaks
    r = make_rig(erp_url, tmp_path, llm)
    try:
        s = await r.orch.start_session(PHONE)
        res = await r.orch.handle_turn(s, "status of ORD-8841")
        assert res.turn.path == "llm_loop_exhausted" and len(res.turn.tool_calls) == 3
        assert r.hitl.list_tickets("OPEN")[0].reason_code == "LLM_LOOP_EXHAUSTED"
    finally:
        await r.erp.aclose()
        r.memory.close()


def test_parse_llm_output_shapes():
    assert parse_llm_output('{"reply": "hi"}') == ("reply", "hi")
    assert parse_llm_output('xx {"tool": "lookup_order", "args": {"order_id": "ORD-1"}} yy')[0] == "tool"
    assert parse_llm_output("plain words") == ("reply", "plain words")
    assert parse_llm_output("") == ("empty", None)
    assert parse_llm_output('{"foo": 1}')[0] == "empty"


# =========================================================================== upstream outage -> structured HITL ticket
async def test_outage_on_lookup_creates_rich_ticket_and_hands_off(seeded, erp_url):
    rig = seeded
    sub = rig.bus.subscribe()
    s = await rig.orch.start_session(PHONE_ALT_FORMAT)
    set_chaos(erp_url, chaos_503_rate=1.0, reset_counters=True)
    r = await rig.orch.handle_turn(s, "Any update?")

    assert r.turn.path == "outage_handoff" and r.handoff and r.turn.policy_status == "UPSTREAM_OUTAGE"
    (ticket,) = rig.hitl.list_tickets("OPEN")
    assert ticket.reason_code == "UPSTREAM_OUTAGE" and ticket.priority == "HIGH" and ticket.ticket_id in r.reply
    assert ticket.order_id == "ORD-8841" and ticket.caller_phone == "9876543210"
    ctx = ticket.context
    assert ctx["failed_endpoint"] == "GET /shipments/by-order/ORD-8841" and ctx["attempts"] == 3
    assert ctx["last_utterance"] == "Any update?" and ctx["session_id"] == s.session_id
    assert "order:ORD-8841.gate_preference = Gate 2" in ctx["recalled_facts"]  # Mnemo context travels with it
    assert erp_get(f"{erp_url}/chaos").json()["injected_503s"] == 3  # 1 try + exactly 2 retries
    assert r.turn.erp_ms is not None and r.turn.erp_ms > 0
    assert any(e.type == "hitl.ticket" and e.data["reason_code"] == "UPSTREAM_OUTAGE" for e in drain(sub))

    set_chaos(erp_url, chaos_503_rate=0.0)
    again = await rig.orch.handle_turn(s, "hello?")
    assert again.turn.path == "handoff_hold"  # handed off cleanly; the agent does not resume on its own


async def test_outage_while_verifying_stated_order_short_circuits(rig, erp_url):
    s = await rig.orch.start_session(PHONE)
    set_chaos(erp_url, chaos_503_rate=1.0, reset_counters=True)
    r = await rig.orch.handle_turn(s, "What's the status of ORD-8852?")
    assert r.turn.path == "outage_handoff" and rig.llm.calls == []
    tickets = rig.hitl.list_tickets("OPEN")
    assert len(tickets) == 1 and tickets[0].context["last_utterance"].startswith("(verifying ORD-8852)")


async def test_llm_unavailable_degrades_to_human_with_ticket(erp_url, tmp_path):
    r = make_rig(erp_url, tmp_path, BrokenLLM())
    try:
        s = await r.orch.start_session(PHONE)
        res = await r.orch.handle_turn(s, "Any update on my delivery?")
        assert res.turn.path == "llm_unavailable" and res.handoff
        assert r.hitl.list_tickets("OPEN")[0].reason_code == "LLM_UNAVAILABLE"
    finally:
        await r.erp.aclose()
        r.memory.close()


@pytest.fixture
def fresh_vox_http():
    """VoxGraph keeps one module-level httpx client bound to the first event loop that used it."""
    ensure_voxgraph_importable()
    from voxgraph.providers import llm as vox_llm

    vox_llm._ollama_http = None
    yield vox_llm
    vox_llm._ollama_http = None


async def test_real_voxgraph_llm_with_ollama_down_degrades_to_human(erp_url, tmp_path, fresh_vox_http):
    llm = VoxGraphLLM("ollama", ollama_base_url="http://127.0.0.1:1", ollama_model="x")
    r = make_rig(erp_url, tmp_path, llm)
    try:
        s = await r.orch.start_session(PHONE)
        res = await r.orch.handle_turn(s, "Any update on my delivery?")
        assert res.turn.path == "llm_unavailable"
        assert r.hitl.list_tickets("OPEN")[0].summary.startswith("LLM call failed")
    finally:
        await r.erp.aclose()
        r.memory.close()


# =========================================================================== VoxGraph LLM client: real TTFT
@pytest.fixture
def fake_ollama():
    app = FastAPI()

    @app.post("/api/chat")
    async def chat(payload: dict):
        async def gen():
            await asyncio.sleep(0.30)  # time to first token
            yield json.dumps({"message": {"content": "Hel"}, "done": False}) + "\n"
            await asyncio.sleep(0.15)
            yield json.dumps({"message": {"content": "lo"}, "done": False}) + "\n"
            yield json.dumps({"message": {"content": ""}, "done": True}) + "\n"

        return StreamingResponse(gen(), media_type="application/x-ndjson")

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    # the shared Ollama client follows HTTP_PROXY; this stand-in is on 127.0.0.1 and must not
    ensure_voxgraph_importable()
    from voxgraph.providers import llm as vox_llm

    vox_llm._ollama_http = None

    def _direct_client():
        if vox_llm._ollama_http is None:
            vox_llm._ollama_http = httpx.AsyncClient(
                trust_env=False, timeout=httpx.Timeout(120.0, connect=5.0),
                limits=httpx.Limits(max_keepalive_connections=2, max_connections=4),
            )
        return vox_llm._ollama_http

    previous = vox_llm._get_ollama_client
    vox_llm._get_ollama_client = _direct_client
    yield f"http://127.0.0.1:{port}"
    vox_llm._get_ollama_client = previous
    vox_llm._ollama_http = None
    server.should_exit = True
    thread.join(timeout=5)


async def test_voxgraph_llm_measures_real_ttft(fake_ollama, fresh_vox_http):
    llm = VoxGraphLLM("ollama", ollama_base_url=fake_ollama, ollama_model="test")
    res = await llm.complete("sys", [{"role": "user", "content": "hi"}])
    assert res.text == "Hello"
    assert res.ttft_ms is not None and res.ttft_ms >= 290
    assert res.total_ms - res.ttft_ms >= 130  # the second chunk really arrived ~150 ms later


# =========================================================================== telemetry + operator bus
def test_telemetry_schema_roundtrip_and_null_semantics(tmp_path):
    import sqlite3

    store = TelemetryStore(tmp_path / "telemetry.db")
    cols = {r[1] for r in sqlite3.connect(tmp_path / "telemetry.db").execute("PRAGMA table_info(turns)")}
    assert {"stt_ms", "mnemo_recall_ms", "erp_ms", "llm_ttft_ms", "tts_ttfa_ms", "policy_status",
            "recalled_facts", "tool_calls"} <= cols
    t = store.record_turn(TurnRecord(session_id="S", turn_index=1, path="llm", utterance="u", reply="r",
                                     llm_ttft_ms=12.5, recalled_facts=["a.b = c"]))
    assert t.id and store.get_turns("S")[0].stt_ms is None
    store.update_turn(t.id, stt_ms=210.0, tts_ttfa_ms=95.5)
    got = store.get_turns("S")[0]
    assert (got.stt_ms, got.tts_ttfa_ms, got.llm_ttft_ms, got.recalled_facts) == (210.0, 95.5, 12.5, ["a.b = c"])
    with pytest.raises(ValueError):
        store.update_turn(t.id, erp_ms=1.0)


def test_operator_websocket_replays_backlog_then_streams_live():
    app = FastAPI()
    app.include_router(telemetry.router)
    app.state.bus = bus = EventBus()
    bus.publish("hitl.ticket", {"ticket_id": "HITL-OLD"}, session_id="S1")  # happened before the console opened
    with TestClient(app) as client:
        with client.websocket_connect("/ws/operator") as ws:
            first = ws.receive_json()
            assert (first["type"], first["data"]["ticket_id"]) == ("hitl.ticket", "HITL-OLD")
            client.portal.call(bus.publish, "policy.blocked", {"code": "POLICY_BLOCKED_CREDIT_CAP"}, "S1")
            client.portal.call(bus.publish, "turn", {"turn_index": 2}, "S1")
            assert [ws.receive_json()["type"], ws.receive_json()["type"]] == ["policy.blocked", "turn"]
    assert bus.subscriber_count == 0  # subscription cleaned up on disconnect


# =========================================================================== VoxGraph seams (real voxgraph modules)
async def test_voxgraph_seams_route_real_pipeline_through_orchestrator(seeded):
    rig = seeded
    ensure_voxgraph_importable()
    from voxgraph.pipeline import llm_stream as vox_llm_stream
    from voxgraph.transport.outbound import WsOutbound

    original = vox_llm_stream.llm_stream
    voice_gateway.install()
    try:
        assert vox_llm_stream.llm_stream is not original
        session = await rig.orch.start_session(PHONE_ALT_FORMAT)
        gs = voice_gateway.GatewayState(rig.orch, session)
        token = voice_gateway._current.set(gs)
        try:
            # VoxGraph's own `logging_llm_stream` (used by its response pipeline) now yields our reply
            tokens = [t async for t in vox_llm_stream.logging_llm_stream("Any update?", [], "", [])]
            reply = "".join(tokens)
            assert "could not access the delivery premises" in reply and "Gate 2" in reply
            row = rig.store.get_turns(session.session_id)[0]
            assert row.reply == reply and row.tts_ttfa_ms is None and gs.pending_tts == (row.id, gs.pending_tts[1])

            # VoxGraph's WsOutbound: first PCM frame after the text reached TTS stamps time-to-first-audio
            sub = rig.bus.subscribe()
            out = WsOutbound(SimpleNamespace())
            await asyncio.sleep(0.02)
            await out.send_bytes(b"\x00\x01\x02\x03")
            await out.send_bytes(b"\x04\x05")  # later frames must not overwrite it
            row = rig.store.get_turns(session.session_id)[0]
            assert row.tts_ttfa_ms is not None and row.tts_ttfa_ms >= 15  # we waited 20 ms (Windows timer slack)
            assert [e.type for e in drain(sub)] == ["turn.updated"]

            # STT seam: lag = final transcript minus the last speech frame of this utterance
            from voxgraph.api import audio as vox_audio

            gs.last_speech_at = time.perf_counter() - 0.55
            msg = SimpleNamespace(is_final=True, start=0.0, duration=0.0,
                                  channel=SimpleNamespace(alternatives=[SimpleNamespace(transcript="any update", words=[])]))
            assert vox_audio.extract_transcript(msg) == "any update"
            assert gs.stt_ms is not None and 400 <= gs.stt_ms <= 800
            gs.stt_ms = None
            vox_audio.extract_transcript(msg)  # speech mark was consumed; a later final must not reuse it
            assert gs.stt_ms is None
        finally:
            voice_gateway._current.reset(token)
    finally:
        voice_gateway.uninstall()
    assert vox_llm_stream.llm_stream is original


def test_gateway_stt_lag_math():
    gs = voice_gateway.GatewayState(None, None)  # type: ignore[arg-type]
    assert gs.note_final_transcript(text="ORD-8841") is None  # no speech frame yet
    gs.last_speech_at = 100.0
    assert gs.note_final_transcript(text="ORD-8841", arrival=100.25) == pytest.approx(250.0)
    assert gs.last_speech_at is None  # this utterance's clock is spent
    assert gs.take_stt_ms() == pytest.approx(250.0) and gs.take_stt_ms() is None
    gs.t0_audio = 100.0  # an empty finalize must not become "time since the call started"
    assert gs.note_final_transcript(0.0, 0.0, arrival=131.0, text="") is None
    assert gs.stt_ms is None
    assert gs.note_final_transcript(text="thanks", arrival=140.0) is None
    assert voice_gateway._pcm_is_speech(b"\x00\x00" * 160) is False
    gs.note_audio(b"\x00\x00" * 160)
    assert gs.last_speech_at is None
    loud = (8000).to_bytes(2, "little", signed=True) * 160
    gs.note_audio(loud)
    assert gs.last_speech_at is not None


# =========================================================================== memory details
def test_session_fact_extractors():
    assert extract_gate("deliver to Gate 2 please") == "Gate 2"
    assert extract_gate("use gate no. 4") == "Gate 4" and extract_gate("Gate B") == "Gate B"
    assert extract_gate("leave it at the gate and go") is None and extract_gate("a gate a guard opens") is None
    assert extract_time_pref("only after 6 PM") == "after 6 PM"
    assert extract_time_pref("deliver > 6 PM") == "after 6 PM"
    assert extract_time_pref("after 6:30 pm") == "after 6:30 PM"
    assert extract_time_pref("before 10") == "before 10 AM"
    assert extract_time_pref("after 18") == "after 6 PM"
    assert extract_time_pref("it was late for the past 3 days") is None
    assert extract_time_pref("after 2 days") is None
    assert extract_frustration("this is the second time") and extract_frustration("I'm fed up") and not extract_frustration("hello")


def test_memory_survives_process_restart_without_overwriting(tmp_path):
    """Mnemo numbers keys from 0 per instance; CallerMemory resumes past stored keys so a restart does not clobber."""
    path = tmp_path / "mnemo.db"
    m1 = CallerMemory(path)
    m1.record_utterance("9876543210", "S1", "first call words", "ORD-8841")
    m1.write_session_facts("9876543210", "S1", SessionFacts(caller={"last_order_id": "ORD-8841"}, orders={"ORD-8841": {"gate_preference": "Gate 2"}}))
    m1.close()
    m2 = CallerMemory(path)  # new process, same file
    m2.record_utterance("9876543210", "S2", "second call words", None)
    m2.write_session_facts("9876543210", "S2", SessionFacts(caller={"name": "Ravi"}, orders={"ORD-8852": {"gate_preference": "Gate 5"}}))
    ctx = m2.recall("9876543210", extra_order_ids=["ORD-8852"])
    m2.close()
    rendered = ctx.rendered()
    assert "order:ORD-8841.gate_preference = Gate 2" in rendered and "order:ORD-8852.gate_preference = Gate 5" in rendered
    assert "caller:9876543210.last_order_id = ORD-8841" in rendered and "caller:9876543210.name = Ravi" in rendered
    assert sorted(ctx.recent_utterances) == ["first call words", "second call words"]
