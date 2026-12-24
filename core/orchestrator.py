"""Per-call orchestration: Mnemo recall -> deterministic fast paths -> LLM tool loop -> Mnemo write-back.

Business rules are NOT here: every action goes through `core.policy.DispatchToolbox`, which runs the
pure policy checks before the ERP is touched. The LLM only proposes JSON tool calls.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable

from pydantic import ValidationError

from core.adapter import UpstreamOutageError, erp_timings, normalize_phone
from core.hitl import EscalationTicket, HitlStore
from core.llm import LLMClient, ensure_voxgraph_importable
from core.memory import CallerMemory, RecalledContext, SessionFacts
from core.observability import span, update_current
from core.policy import (
    CONFIRMATION_REQUIRED_TOOLS,
    CallerSession,
    DispatchToolbox,
    EscalateHumanInput,
    LookupOrderInput,
    RequestCreditInput,
    RescheduleSlotInput,
    check_order_confirmation,
    ticket_context,
)
from core.telemetry import EventBus, Stopwatch, TelemetryStore, ToolCallRecord, TurnRecord

# --------------------------------------------------------------------------- deterministic fast-path matchers
_ORDER_ID = re.compile(r"\bORD[-\s]?(\d{3,10})\b", re.I)
_HANDOFF = [
    re.compile(p, re.I)
    for p in (
        r"\bhuman\b",
        r"\bsupervisor\b",
        r"\bmanager\b",
        r"\b(?:talk|speak|connect|transfer|put)\w*\s+(?:me\s+)?(?:to|with|through)\s+(?:a|an|the|your)?\s*"
        r"(?:live\s+|real\s+|human\s+|customer\s+\w+\s+)?(?:agent|representative|person|someone|operator)\b",
        r"\b(?:get me|i want|i need|give me)\s+(?:an?\s+)?(?:agent|representative|operator)\b",
        r"^\W*(?:an?\s+)?(?:agent|operator|representative)\W*$",
    )
]


_DOMAIN_WORDS = re.compile(
    r"\b(order|orders|delivery|deliver\w*|shipment|package|parcel|status|update|credit|refund|reschedul\w*|"
    r"slot|address|gate|late|missing|damaged|track\w*)\b",
    re.I,
)


_SPOKEN_SPLIT = re.compile(r"\border\s+(\d{3,5})\s+and\s+(\d{1,4})\b", re.I)
_SPOKEN_BARE = re.compile(r"\border(?:\s+(?:in|number|no|id))?\s+(\d{4})\b(?!\s+and\s+\d)", re.I)
_SPOKEN_ORD = re.compile(r"\bORD\s+(\d{3,10})\b", re.I)


def normalize_spoken_order_ids(text: str) -> str:
    """Rewrite the order ids Deepgram actually emits into `ORD-####` before any matcher runs.

    "ORD 8841", "order 8841" and "order in 8841" are the easy ones. "order 8800 and 41" is how "8841" comes back
    when the model hears it as a sum; only a total that lands on four digits is rewritten, so two
    real order numbers joined by "and" (8841 + 8852) are left alone."""

    def _sum(m: re.Match) -> str:
        total = int(m.group(1)) + int(m.group(2))
        return f"ORD-{total}" if 1000 <= total <= 9999 else m.group(0)

    text = _SPOKEN_SPLIT.sub(_sum, text)
    text = _SPOKEN_BARE.sub(r"ORD-\1", text)
    return _SPOKEN_ORD.sub(r"ORD-\1", text)


def extract_order_id(text: str) -> str | None:
    m = _ORDER_ID.search(text)
    return f"ORD-{m.group(1)}" if m else None


def extract_order_ids(text: str) -> list[str]:
    """Every order id the caller spoke, in order, de-duplicated."""
    return list(dict.fromkeys(f"ORD-{n}" for n in _ORDER_ID.findall(text)))


def wants_human(text: str) -> bool:
    return any(p.search(text) for p in _HANDOFF)


def mask_phone(phone: str | None) -> str | None:
    return f"******{phone[-4:]}" if phone else None


def parse_llm_output(text: str) -> tuple[str, Any]:
    """('tool', {"tool":..,"args":..}) | ('reply', str) | ('empty', None).
    Accepts a JSON object anywhere in the text; falls back to treating plain text as the spoken reply."""
    text = text.strip()
    if not text:
        return "empty", None
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            args = obj.get("args")
            return "tool", {"tool": obj["tool"], "args": args if isinstance(args, dict) else {}}
        if isinstance(obj, dict) and isinstance(obj.get("reply"), str) and obj["reply"].strip():
            return "reply", obj["reply"].strip()
    cleaned = re.sub(r"^```\w*\s*|\s*```$", "", text).strip()
    return ("reply", cleaned) if cleaned and not cleaned.startswith("{") else ("empty", None)


_TOOL_INPUTS = {
    "lookup_order": LookupOrderInput,
    "reschedule_slot": RescheduleSlotInput,
    "request_credit": RequestCreditInput,
    "escalate_human": EscalateHumanInput,
}

_POLICY_FALLBACK_REPLIES = {
    "POLICY_BLOCKED_CREDIT_CAP": "I can't approve a credit of that size on my own, so I've passed it to a colleague who will follow up.",
    "POLICY_BLOCKED_LOCKED_STATUS": "That order is already out for delivery or delivered, so I can't change its slot or address now.",
    "POLICY_BLOCKED_UNVERIFIED": "I can't share or change that until I've verified your phone number or order ID.",
    "POLICY_BLOCKED_UNKNOWN_STATUS": "I can't change that order right now, so I've asked a colleague to review it.",
    "POLICY_NEEDS_CONFIRMATION": "Just to be sure I change the right one, could you tell me the exact order ID?",
}


# --------------------------------------------------------------------------- session / result types
@dataclass
class CallSession:
    session_id: str
    phone: str | None
    caller: CallerSession
    recalled: RecalledContext
    started_at: float = field(default_factory=time.perf_counter)
    order_ids_seen: list[str] = field(default_factory=list)
    open_order_ids: list[str] = field(default_factory=list)  # ERP: undelivered orders on the verified phone
    stated_now: list[str] = field(default_factory=list)  # order ids the caller spoke in the current turn...
    stated_prev: list[str] = field(default_factory=list)  # ...and in the turn immediately before it
    active_order_id: str | None = None
    history: list[dict] = field(default_factory=list)
    utterances: list[str] = field(default_factory=list)
    turn_index: int = 0
    handoff_ticket_id: str | None = None
    last_status: tuple[str, str] | None = None
    # session-start work, attributed to the first turn's telemetry
    pending_recall_ms: float | None = None
    pending_erp_ms: float | None = None
    # audio-path hooks (set by the VoxGraph gateway)
    stt_ms: float | None = None

    @property
    def handed_off(self) -> bool:
        return self.handoff_ticket_id is not None


@dataclass
class TurnResult:
    reply: str
    turn: TurnRecord
    handoff: bool = False


@dataclass
class SessionSummary:
    session_id: str
    facts: SessionFacts
    written: list[str]
    write_ms: float


@dataclass
class _TurnAcc:
    recall_ms: float | None = None
    erp_ms: float | None = None
    llm_ttft_ms: float | None = None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    policy_status: str = "NONE"

    def add_recall(self, ms: float | None) -> None:
        if ms is not None:
            self.recall_ms = (self.recall_ms or 0.0) + ms

    def add_erp(self, ms: float | None) -> None:
        if ms is not None:
            self.erp_ms = (self.erp_ms or 0.0) + ms


def _default_smalltalk() -> Callable[[str, list[str]], str | None]:
    ensure_voxgraph_importable()
    from voxgraph.voice.intents import try_direct_voice_reply  # noqa: PLC0415

    return try_direct_voice_reply


# --------------------------------------------------------------------------- orchestrator
class DispatchOrchestrator:
    def __init__(
        self,
        *,
        toolbox: DispatchToolbox,
        memory: CallerMemory,
        llm: LLMClient,
        telemetry: TelemetryStore,
        bus: EventBus,
        smalltalk: Callable[[str, list[str]], str | None] | None = None,
        max_tool_steps: int = 3,
        history_turns: int = 6,
    ):
        self.toolbox = toolbox
        self.hitl: HitlStore = toolbox.hitl
        self.memory = memory
        self.llm = llm
        self.telemetry = telemetry
        self.bus = bus
        self._smalltalk = smalltalk
        self.max_tool_steps = max_tool_steps
        self.history_turns = history_turns
        self.hitl.add_listener(self._on_ticket)

    # ---- events -----------------------------------------------------------------------------
    def _on_ticket(self, ticket: EscalationTicket) -> None:
        self.bus.publish("hitl.ticket", ticket.model_dump(), session_id=ticket.context.get("session_id"))

    def _ticket_ctx(self, s: CallSession, utterance: str) -> dict:
        return {
            "session_id": s.session_id,
            "turn_index": s.turn_index,
            "caller_phone": s.phone,
            "last_utterance": utterance,
            "active_order_id": s.active_order_id,
            "verified": s.caller.model_dump(),
            "recalled_facts": s.recalled.rendered(),
        }

    # ---- session start ----------------------------------------------------------------------
    async def start_session(self, phone_raw: str | None, session_id: str | None = None) -> CallSession:
        phone = normalize_phone(phone_raw)
        with Stopwatch() as sw:
            recalled = self.memory.recall(phone)
        s = CallSession(
            session_id=session_id or f"S-{uuid.uuid4().hex[:8]}",
            phone=phone,
            caller=CallerSession(),
            recalled=recalled,
            pending_recall_ms=sw.ms if phone else None,
        )
        if recalled.last_order_id:
            s.active_order_id = recalled.last_order_id  # memory-suggested focus until the caller says otherwise
        if phone:  # caller-ID verification: the phone must exist in the ERP
            sink: list[float] = []
            tok = erp_timings.set(sink)
            tok2 = ticket_context.set({"session_id": s.session_id, "stage": "session_start", "caller_phone": phone,
                                       "recalled_facts": recalled.rendered()})
            try:
                out = await self.toolbox.verify_caller(phone=phone)
            finally:
                erp_timings.reset(tok)
                ticket_context.reset(tok2)
            s.pending_erp_ms = sum(sink) if sink else None
            if out.decision.allowed:
                s.caller = out.session
                s.open_order_ids = list(out.open_order_ids)
        self.bus.publish(
            "session.started",
            {
                "phone_masked": mask_phone(phone),
                "recalled_facts": recalled.rendered(),
                "verified": s.caller.model_dump(),
                "mnemo_recall_ms": s.pending_recall_ms,
                "erp_ms": s.pending_erp_ms,
            },
            session_id=s.session_id,
        )
        return s

    # ---- one conversational turn --------------------------------------------------------------
    async def handle_turn(self, s: CallSession, utterance: str, *, stt_ms: float | None = None) -> TurnResult:
        with span("handle_voice_turn", session_id=s.session_id):
            return await self._handle_turn(s, utterance, stt_ms=stt_ms)

    async def _handle_turn(self, s: CallSession, utterance: str, *, stt_ms: float | None = None) -> TurnResult:
        t0 = time.perf_counter()
        s.turn_index += 1
        utterance = normalize_spoken_order_ids(utterance.strip())
        s.utterances.append(utterance)
        s.stated_prev, s.stated_now = s.stated_now, extract_order_ids(utterance)
        acc = _TurnAcc()
        acc.add_recall(s.pending_recall_ms)
        acc.add_erp(s.pending_erp_ms)
        s.pending_recall_ms = s.pending_erp_ms = None
        stt_ms = stt_ms if stt_ms is not None else s.stt_ms
        s.stt_ms = None
        if stt_ms is not None:
            with span("stt_decode", stt_ms=stt_ms):
                pass

        # 1. deterministic: order-id extraction (+ verification and order-scoped recall)
        oid = extract_order_id(utterance)
        outage_ticket: str | None = None
        if oid:
            if oid not in s.order_ids_seen:
                s.order_ids_seen.append(oid)
            s.active_order_id = oid
            outage_ticket = await self._verify_stated_order(s, oid, acc)
            if not any(f.entity == f"order:{oid}" for f in s.recalled.facts):
                with Stopwatch() as sw:
                    new = self.memory.recall_orders([oid])
                acc.add_recall(sw.ms)
                s.recalled.facts.extend(new)
        self.memory.record_utterance(s.phone, s.session_id, utterance, s.active_order_id)

        if outage_ticket:  # ERP down while verifying: the toolbox already opened the ticket; hand off cleanly
            s.handoff_ticket_id = outage_ticket
            acc.policy_status = "UPSTREAM_OUTAGE"
            return await self._finish(
                s, utterance, "outage_handoff", self._outage_reply(outage_ticket), acc, t0, stt_ms,
                ticket_ids=[outage_ticket],
            )

        # 2. deterministic: already handed off / explicit human request
        if s.handed_off:
            reply = f"A colleague has already been notified, reference {s.handoff_ticket_id}. Please stay on the line."
            return await self._finish(s, utterance, "handoff_hold", reply, acc, t0, stt_ms)
        if wants_human(utterance):
            ticket = await self.hitl.escalate(
                reason_code="CALLER_REQUESTED_HUMAN",
                summary=f"Caller asked for a human: {utterance!r}",
                priority="MEDIUM",
                order_id=s.active_order_id,
                caller_phone=s.phone,
                context=self._ticket_ctx(s, utterance),
            )
            s.handoff_ticket_id = ticket.ticket_id
            reply = (f"Of course. I'm connecting you to a colleague now. Your reference is {ticket.ticket_id}, "
                     "and they'll see the details of this call.")
            return await self._finish(s, utterance, "human_handoff", reply, acc, t0, stt_ms, ticket_ids=[ticket.ticket_id])

        # 3. deterministic: VoxGraph's pre-LLM intent replies (greeting / presence / "my name")
        # (VoxGraph's regexes are generic, e.g. "what's up with my order" would hit its small-talk rule,
        # so anything that sounds like a logistics request skips this path.)
        if not oid and not _DOMAIN_WORDS.search(utterance):
            smalltalk = self._smalltalk or _default_smalltalk()
            name = s.recalled.get(f"caller:{s.phone}", "name") if s.phone else None
            quick = smalltalk(utterance, [f"User's name is {name}."] if name else [])
            if quick:
                return await self._finish(s, utterance, "smalltalk", quick, acc, t0, stt_ms)

        # 4. LLM tool loop
        return await self._llm_loop(s, utterance, acc, t0, stt_ms)

    @staticmethod
    def _outage_reply(ticket_id: str | None) -> str:
        return ("I'm having trouble reaching our order system right now. I've asked a colleague to "
                f"follow up with you; your reference is {ticket_id or 'pending'}.")

    async def _verify_stated_order(self, s: CallSession, oid: str, acc: _TurnAcc) -> str | None:
        """Verify the order id the caller stated. Returns an outage ticket id if the ERP was unreachable."""
        if s.caller.verified_order_id == oid:
            return None
        sink: list[float] = []
        tok = erp_timings.set(sink)
        tok2 = ticket_context.set(self._ticket_ctx(s, f"(verifying {oid})"))
        try:
            out = await self.toolbox.verify_caller(phone=s.phone, order_id=oid) if s.phone else \
                await self.toolbox.verify_caller(order_id=oid)
            # Fall back to order-ID-only verification only when caller-ID did NOT verify: if the calling
            # number owns orders and this one is not among them, do not let an order id alone unlock it.
            if not out.decision.allowed and out.decision.code != "UPSTREAM_OUTAGE" and s.phone and not s.caller.verified_phone:
                out = await self.toolbox.verify_caller(order_id=oid)
        finally:
            erp_timings.reset(tok)
            ticket_context.reset(tok2)
        acc.add_erp(sum(sink) if sink else None)
        if out.decision.code == "UPSTREAM_OUTAGE":
            return out.ticket_id
        if out.decision.allowed:
            s.caller = CallerSession(
                verified_phone=s.caller.verified_phone or out.session.verified_phone,
                verified_order_id=oid,
            )
        return None

    # ---- LLM loop -----------------------------------------------------------------------------
    def _system_prompt(self, s: CallSession) -> str:
        r = s.recalled
        memory_lines = "\n".join(f"- {line}" for line in r.rendered()) or "- (nothing remembered for this caller)"
        recent = "\n".join(f"- {u}" for u in r.recent_utterances) or "- (none)"
        verified = (
            "verified via " + ", ".join(
                p for p in (
                    "caller-ID phone" if s.caller.verified_phone else "",
                    f"order {s.caller.verified_order_id}" if s.caller.verified_order_id else "",
                ) if p
            )
            if (s.caller.verified_phone or s.caller.verified_order_id) else "NOT VERIFIED"
        )
        active = s.active_order_id or "none"
        return f"""You are DispatchDesk, a calm, concise voice agent for a logistics company. Today is {date.today().isoformat()}.
You never decide business rules: you call tools, and the system enforces policy. Never invent order data; only state what a tool returned. An address from the ERP is a delivery address: say it with those words and the exact text the tool returned. Never call it a hub, warehouse, depot, or any facility the tool did not name.

CALLER: phone {mask_phone(s.phone) or 'unknown'} | identity: {verified}
ACTIVE ORDER: {active}  (stated by the caller or remembered from an earlier call; if several orders are plausible, ask)
MEMORY FROM EARLIER CALLS (may be stale; the ERP is the source of truth):
{memory_lines}
CALLER'S RECENT WORDS (earlier calls):
{recent}

TOOLS (reply with exactly ONE JSON object per message):
  {{"tool": "lookup_order", "args": {{"order_id": "ORD-1234"}}}}        (or {{"phone": "<10+ digit phone>"}})
  {{"tool": "reschedule_slot", "args": {{"order_id": "ORD-1234", "new_date": "YYYY-MM-DD", "window": "09-12|12-15|15-18", "new_address": "optional"}}}}
  {{"tool": "request_credit", "args": {{"order_id": "ORD-1234", "amount_inr": 500, "reason": "short reason"}}}}
  {{"tool": "escalate_human", "args": {{"reason": "why", "order_id": "optional", "priority": "LOW|MEDIUM|HIGH"}}}}
When you are ready to speak to the caller reply with: {{"reply": "at most 2 short spoken sentences"}}

RULES:
- After a TOOL_RESULT, speak to the caller. If decision.allowed is false, explain decision.reason calmly and in plain words; never argue, never offer a workaround that bypasses it. If decision.requires_hitl is true, tell the caller a colleague will follow up and give ticket_id.
- If decision.code is POLICY_NEEDS_CONFIRMATION, the caller has several orders and did not say which: ask them to say the exact order ID, make no other tool call, and only retry after they have named it.
- Before request_credit or reschedule_slot, if the caller has more than one order and has not named one, ask which order instead of guessing.
- Use remembered preferences (gate, delivery time) when relevant, and say you have them on file.
- Do not read raw status codes aloud; use status_summary."""

    async def _llm_loop(self, s: CallSession, utterance: str, acc: _TurnAcc, t0: float, stt_ms: float | None) -> TurnResult:
        system = self._system_prompt(s)
        messages = [*s.history[-2 * self.history_turns:], {"role": "user", "content": utterance}]
        tickets: list[str] = []
        executed = 0
        reply: str | None = None
        path = "llm"
        for _ in range(self.max_tool_steps + 2):
            try:
                with span("llm_response") as llm_span:
                    res = await self.llm.complete(system, messages)
                    llm_span.update(metadata={"llm_ttft_ms": res.ttft_ms, "llm_total_ms": res.total_ms})
            except Exception as exc:  # noqa: BLE001 - model down must degrade to a human, not crash the call
                if acc.tool_calls and acc.policy_status in _POLICY_FALLBACK_REPLIES:
                    reply = _POLICY_FALLBACK_REPLIES.get(acc.policy_status, "I can't do that automatically.")
                    path = "llm_unavailable"
                    break
                ticket = await self.hitl.escalate(
                    reason_code="LLM_UNAVAILABLE", summary=f"LLM call failed: {type(exc).__name__}: {exc}"[:300],
                    priority="HIGH", order_id=s.active_order_id, caller_phone=s.phone,
                    context=self._ticket_ctx(s, utterance),
                )
                s.handoff_ticket_id = ticket.ticket_id
                tickets.append(ticket.ticket_id)
                reply = (f"I'm having trouble on my side, so I'm handing you to a colleague. "
                         f"Your reference is {ticket.ticket_id}.")
                path = "llm_unavailable"
                break
            if acc.llm_ttft_ms is None:
                acc.llm_ttft_ms = res.ttft_ms
            kind, payload = parse_llm_output(res.text)
            if kind == "reply":
                reply = payload
                break
            if kind == "empty":
                messages += [{"role": "assistant", "content": res.text or "(empty)"},
                             {"role": "user", "content": 'SYSTEM: respond with one JSON object: a tool call or {"reply": "..."}'}]
                continue
            if executed >= self.max_tool_steps:
                break
            executed += 1
            result, outage = await self._run_tool(s, payload["tool"], payload["args"], utterance, acc, tickets)
            if outage:
                s.handoff_ticket_id = tickets[-1] if tickets else None
                reply = self._outage_reply(tickets[-1] if tickets else None)
                path = "outage_handoff"
                break
            messages += [{"role": "assistant", "content": json.dumps(payload)},
                         {"role": "user", "content": f"TOOL_RESULT: {json.dumps(result)}"}]

        if reply is None:  # loop exhausted without a spoken answer
            ticket = await self.hitl.escalate(
                reason_code="LLM_LOOP_EXHAUSTED", summary="Agent could not produce a reply within the tool-step budget.",
                priority="MEDIUM", order_id=s.active_order_id, caller_phone=s.phone,
                context=self._ticket_ctx(s, utterance),
            )
            s.handoff_ticket_id = ticket.ticket_id
            tickets.append(ticket.ticket_id)
            reply = f"Let me get a colleague to help with that. Your reference is {ticket.ticket_id}."
            path = "llm_loop_exhausted"
        return await self._finish(s, utterance, path, reply, acc, t0, stt_ms, ticket_ids=tickets)

    async def _run_tool(
        self, s: CallSession, name: str, args: dict, utterance: str, acc: _TurnAcc, tickets: list[str]
    ) -> tuple[dict, bool]:
        """Validate -> policy-gated execution. Returns (result for the LLM, upstream_outage?)."""
        rec = ToolCallRecord(tool=name, args=args)
        acc.tool_calls.append(rec)
        with span("policy_gate_check", tool=name) as gate:
            result, outage = await self._run_tool_gated(s, name, args, utterance, acc, tickets, rec)
            gate.update(metadata={
                "tool": name, "allowed": rec.allowed, "policy_code": rec.code,
                "circuit_breaker": self.toolbox.erp.breaker.state,
            })
            return result, outage

    async def _run_tool_gated(
        self, s: CallSession, name: str, args: dict, utterance: str, acc: _TurnAcc, tickets: list[str],
        rec: ToolCallRecord,
    ) -> tuple[dict, bool]:
        model_cls = _TOOL_INPUTS.get(name)
        if model_cls is None:
            rec.error = "unknown tool"
            return {"error": f"unknown tool {name!r}; use one of {sorted(_TOOL_INPUTS)}"}, False
        try:
            model = model_cls.model_validate(args)
        except ValidationError as exc:
            rec.error = "invalid arguments"
            return {"error": "invalid arguments", "details": [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]}, False

        if name in CONFIRMATION_REQUIRED_TOOLS:  # multi-order ambiguity guard (deterministic, before any ERP call)
            known = {*s.open_order_ids, *s.order_ids_seen, *s.recalled.known_order_ids}
            d = check_order_confirmation(model.order_id, known, s.stated_now, s.stated_prev)
            if not d.allowed:
                rec.allowed, rec.code = False, d.code
                if not acc.policy_status.startswith(("POLICY_BLOCKED", "UPSTREAM")):
                    acc.policy_status = d.code
                self.bus.publish(
                    "policy.blocked",
                    {"code": d.code, "reason": d.reason, "requires_hitl": d.requires_hitl, "tool": name,
                     "order_id": model.order_id, "ticket_id": None, "utterance": utterance},
                    session_id=s.session_id,
                )
                return {"decision": d.model_dump(), "ticket_id": None}, False

        sink: list[float] = []
        tok = erp_timings.set(sink)
        tok2 = ticket_context.set(self._ticket_ctx(s, utterance))
        try:
            out = await getattr(self.toolbox, name)(s.caller, model)
        except UpstreamOutageError as exc:  # defensive: the toolbox already converts these
            ticket = await self.hitl.escalate(
                reason_code="UPSTREAM_OUTAGE", summary=str(exc), priority="HIGH", order_id=s.active_order_id,
                caller_phone=s.phone,
                context={**self._ticket_ctx(s, utterance), "operation": exc.operation, "failed_endpoint": exc.endpoint,
                         "attempts": exc.attempts, "last_error": exc.last_error},
            )
            rec.code, rec.allowed, rec.ticket_id = "UPSTREAM_OUTAGE", False, ticket.ticket_id
            tickets.append(ticket.ticket_id)
            acc.policy_status = "UPSTREAM_OUTAGE"
            return {}, True
        finally:
            erp_timings.reset(tok)
            ticket_context.reset(tok2)

        rec.erp_ms = sum(sink) if sink else None
        acc.add_erp(rec.erp_ms)
        d = out.decision
        rec.allowed, rec.code, rec.ticket_id = d.allowed, d.code, out.ticket_id
        if out.ticket_id:
            tickets.append(out.ticket_id)
        if d.code == "UPSTREAM_OUTAGE":
            acc.policy_status = "UPSTREAM_OUTAGE"
            return {}, True
        if d.code.startswith("POLICY_BLOCKED"):
            acc.policy_status = d.code
            self.bus.publish(
                "policy.blocked",
                {"code": d.code, "reason": d.reason, "requires_hitl": d.requires_hitl, "tool": name,
                 "order_id": args.get("order_id") or s.active_order_id, "ticket_id": out.ticket_id,
                 "utterance": utterance},
                session_id=s.session_id,
            )
        elif d.allowed and not acc.policy_status.startswith(("POLICY_BLOCKED", "UPSTREAM")):
            acc.policy_status = "ALLOWED"
        orders = getattr(out, "orders", None)
        if orders:
            first = next((o for o in orders if o.order_id == s.active_order_id), orders[0])
            s.last_status = (first.order_id, first.status.value)
        order = getattr(out, "order", None)
        if order is not None:
            s.last_status = (order.order_id, order.status.value)
        return out.model_dump(mode="json"), False

    # ---- finish a turn ----------------------------------------------------------------------
    async def _finish(
        self, s: CallSession, utterance: str, path: str, reply: str, acc: _TurnAcc, t0: float,
        stt_ms: float | None, ticket_ids: list[str] | None = None,
    ) -> TurnResult:
        s.history += [{"role": "user", "content": utterance}, {"role": "assistant", "content": reply}]
        turn = TurnRecord(
            session_id=s.session_id,
            turn_index=s.turn_index,
            phone_masked=mask_phone(s.phone),
            path=path,
            utterance=utterance,
            reply=reply,
            stt_ms=stt_ms,
            mnemo_recall_ms=acc.recall_ms,
            erp_ms=acc.erp_ms,
            llm_ttft_ms=acc.llm_ttft_ms,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            policy_status=acc.policy_status,
            recalled_facts=s.recalled.rendered(),
            tool_calls=acc.tool_calls,
        )
        turn = self.telemetry.record_turn(turn)
        self.bus.publish("turn", turn.model_dump(), session_id=s.session_id)
        update_current(
            total_ms=turn.total_ms, stt_ms=turn.stt_ms, mnemo_recall_ms=turn.mnemo_recall_ms,
            erp_ms=turn.erp_ms, llm_ttft_ms=turn.llm_ttft_ms, policy_status=turn.policy_status,
            circuit_breaker=self.toolbox.erp.breaker.state,
        )
        return TurnResult(reply=reply, turn=turn, handoff=s.handed_off)

    # ---- session close ------------------------------------------------------------------------
    async def close_session(self, s: CallSession) -> SessionSummary:
        """Extract structured facts from the call and write them to Mnemo so the next call recalls them."""
        with Stopwatch() as sw:
            facts = self.memory.extract_session_facts(
                s.utterances,
                active_order_id=s.active_order_id,
                order_ids_seen=s.order_ids_seen,
                prior=s.recalled,
                last_status=s.last_status,
            )
            written = self.memory.write_session_facts(s.phone, s.session_id, facts)
        summary = SessionSummary(s.session_id, facts, written, sw.ms)
        self.bus.publish(
            "session.closed",
            {"turns": s.turn_index, "facts_written": written, "mnemo_write_ms": sw.ms,
             "duration_s": time.perf_counter() - s.started_at, "handoff_ticket_id": s.handoff_ticket_id},
            session_id=s.session_id,
        )
        return summary
