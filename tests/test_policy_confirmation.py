"""Multi-order ambiguity guard: pure-function rules, plus the orchestrator carve-outs the guardrail suite doesn't cover."""
import json

import pytest

from core.policy import CONFIRMATION_REQUIRED_TOOLS, check_order_confirmation
from testsupport import FixedLLM, make_rig, raw_order


def test_pure_rule_matrix():
    two = {"ORD-8841", "ORD-8852"}
    block = lambda **k: check_order_confirmation("ORD-8841", two, **k)  # noqa: E731
    d = block(stated_now=[], stated_prev=[])
    assert (d.allowed, d.code, d.requires_hitl) == (False, "POLICY_NEEDS_CONFIRMATION", False)
    assert "exact order ID" in d.reason and "ORD-8852" not in d.reason  # asks, and does not enumerate other orders
    assert block(stated_now=["ORD-8841"], stated_prev=[]).allowed  # named now
    assert block(stated_now=[], stated_prev=["ORD-8841"]).allowed  # named in the immediately preceding turn
    assert not block(stated_now=["ORD-8852"], stated_prev=[]).allowed  # named a DIFFERENT order than the model picked
    assert check_order_confirmation("ORD-8841", {"ORD-8841"}, [], []).allowed  # one order: nothing to disambiguate
    assert check_order_confirmation("ORD-8841", set(), [], []).allowed
    assert CONFIRMATION_REQUIRED_TOOLS == {"request_credit", "reschedule_slot"}  # reads are never held


async def test_orchestrator_applies_guard_only_to_mutations_and_only_for_multi_order_callers(erp_url, tmp_path):
    lookup = json.dumps({"tool": "lookup_order", "args": {"order_id": "ORD-8841"}})
    credit_8842 = json.dumps({"tool": "request_credit", "args": {"order_id": "ORD-8842", "amount_inr": 100, "reason": "late"}})
    say = json.dumps({"reply": "ok"})
    rig = make_rig(erp_url, tmp_path, FixedLLM(lookup, say, credit_8842, say))
    try:
        multi = await rig.orch.start_session("+91 98765-43210")  # 3 orders
        r = await rig.orch.handle_turn(multi, "what is going on with that delivery?")
        assert [(c.tool, c.allowed) for c in r.turn.tool_calls] == [("lookup_order", True)]  # reads pass unprompted

        single = await rig.orch.start_session("09820011224")  # owns ORD-8842 only
        assert len(single.open_order_ids) == 1
        before = raw_order(erp_url, "ORD-8842")["credit_inr"]
        r = await rig.orch.handle_turn(single, "please give me a small credit for the delay")
        assert [(c.tool, c.allowed) for c in r.turn.tool_calls] == [("request_credit", True)]  # nothing ambiguous
        assert raw_order(erp_url, "ORD-8842")["credit_inr"] - before == 100
    finally:
        await rig.aclose()
