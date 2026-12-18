"""Deterministic tool contracts + hard policy gate.

Every business rule is enforced here in plain Python. The LLM only *proposes* tool
calls (the Pydantic inputs below); `DispatchToolbox` is the only path to the ERP and
it consults the pure `check_*` functions before every action.

`CallerSession` is server-side state. It is never populated from model/tool arguments.
"""
from __future__ import annotations

import re
from contextvars import ContextVar
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.adapter import (
    ERPClient,
    NormalizedStatus,
    Shipment,
    UpstreamOutageError,
    normalize_phone,
)
from core.hitl import HitlStore

#: Per-task extra context (session id, recalled memory, last utterance...) merged into every HITL
#: ticket the toolbox opens. Set by the orchestrator around tool calls; isolated per asyncio task.
ticket_context: ContextVar[dict] = ContextVar("ticket_context", default={})

AUTONOMOUS_CREDIT_CAP_INR = 2000
LOCKED_STATUSES = frozenset({NormalizedStatus.OUT_FOR_DELIVERY, NormalizedStatus.DELV_OK})
SLOT_WINDOWS = ("09-12", "12-15", "15-18")


# --------------------------------------------------------------------------- decision
class PolicyDecision(BaseModel):
    allowed: bool
    code: str
    reason: str
    requires_hitl: bool = False


def _allow(reason: str = "Allowed.") -> PolicyDecision:
    return PolicyDecision(allowed=True, code="POLICY_OK", reason=reason, requires_hitl=False)


def _block(code: str, reason: str, requires_hitl: bool = False) -> PolicyDecision:
    return PolicyDecision(allowed=False, code=code, reason=reason, requires_hitl=requires_hitl)


# --------------------------------------------------------------------------- session
class CallerSession(BaseModel):
    """What the caller has *verified* so far (phone and/or order id), normalized."""

    model_config = ConfigDict(extra="forbid")

    verified_phone: str | None = None
    verified_order_id: str | None = None

    @field_validator("verified_phone", mode="before")
    @classmethod
    def _norm_phone(cls, v):
        if v is None:
            return None
        n = normalize_phone(v)
        if n is None:
            raise ValueError("verified_phone must contain at least 10 digits")
        return n

    @field_validator("verified_order_id", mode="before")
    @classmethod
    def _norm_order(cls, v):
        return v.strip().upper() if isinstance(v, str) else v


# --------------------------------------------------------------------------- tool contracts
_ORDER_RE = re.compile(r"^ORD-\d{3,10}$")


def _norm_order_id(v: str) -> str:
    v = v.strip().upper()
    if not _ORDER_RE.match(v):
        raise ValueError("order_id must look like ORD-1234")
    return v


class _ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class LookupOrderInput(_ToolInput):
    order_id: str | None = None
    phone: str | None = None

    @field_validator("order_id")
    @classmethod
    def _o(cls, v):
        return None if v is None else _norm_order_id(v)

    @field_validator("phone")
    @classmethod
    def _p(cls, v):
        if v is not None and normalize_phone(v) is None:
            raise ValueError("phone must contain at least 10 digits")
        return v

    @model_validator(mode="after")
    def _one_required(self):
        if not (self.order_id or self.phone):
            raise ValueError("Provide order_id or phone")
        return self


class RescheduleSlotInput(_ToolInput):
    order_id: str
    new_date: date
    window: Literal["09-12", "12-15", "15-18"]
    new_address: str | None = Field(default=None, min_length=5, max_length=300)

    @field_validator("order_id")
    @classmethod
    def _o(cls, v):
        return _norm_order_id(v)

    @field_validator("new_date")
    @classmethod
    def _not_past(cls, v: date):
        if v < date.today():
            raise ValueError("new_date cannot be in the past")
        return v


class RequestCreditInput(_ToolInput):
    order_id: str
    amount_inr: int = Field(gt=0, le=10_000_000)
    reason: str = Field(min_length=3, max_length=200)

    @field_validator("order_id")
    @classmethod
    def _o(cls, v):
        return _norm_order_id(v)


class EscalateHumanInput(_ToolInput):
    reason: str = Field(min_length=3, max_length=500)
    order_id: str | None = None
    priority: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"

    @field_validator("order_id")
    @classmethod
    def _o(cls, v):
        return None if v is None else _norm_order_id(v)


class OrderView(BaseModel):
    """What the voice agent may see/speak. Phone is masked."""

    order_id: str
    customer_name: str
    phone_masked: str
    status: NormalizedStatus
    status_summary: str
    order_value_inr: int
    delivery_address: str
    slot: str | None
    credit_issued_inr: int

    @classmethod
    def from_shipment(cls, s: Shipment) -> "OrderView":
        return cls(
            order_id=s.order_id, customer_name=s.customer_name, phone_masked=f"******{s.phone[-4:]}",
            status=s.status, status_summary=s.status_summary, order_value_inr=s.order_value_inr,
            delivery_address=s.delivery_address, slot=s.slot, credit_issued_inr=s.credit_issued_inr,
        )


class _ToolOutput(BaseModel):
    decision: PolicyDecision
    ticket_id: str | None = None


class VerifyCallerOutput(_ToolOutput):
    session: CallerSession = CallerSession()
    #: not-yet-delivered orders on the verified phone (server-side context for the ambiguity guard)
    open_order_ids: list[str] = []


class LookupOrderOutput(_ToolOutput):
    orders: list[OrderView] = []


class RescheduleSlotOutput(_ToolOutput):
    order: OrderView | None = None


class RequestCreditOutput(_ToolOutput):
    credit_applied_inr: int = 0
    total_credit_issued_inr: int | None = None


class EscalateHumanOutput(_ToolOutput):
    ticket_status: str = "OPEN"


# --------------------------------------------------------------------------- pure policy rules
def check_verification(session: CallerSession) -> PolicyDecision:
    """Rule 1a: no data without a verified phone or order id."""
    if session.verified_phone or session.verified_order_id:
        return _allow()
    return _block(
        "POLICY_BLOCKED_UNVERIFIED",
        "Caller has not verified a phone number or order ID; order details cannot be disclosed.",
    )


def check_lookup_scope(session: CallerSession, order_id: str | None, phone: str | None) -> PolicyDecision:
    """Rule 1b (pre-fetch): the identifiers asked about must be the ones verified."""
    base = check_verification(session)
    if not base.allowed:
        return base
    if phone is not None and normalize_phone(phone) != session.verified_phone:
        return _block("POLICY_BLOCKED_UNVERIFIED", "Requested phone does not match the verified phone.")
    if order_id is not None and order_id != session.verified_order_id and session.verified_phone is None:
        return _block("POLICY_BLOCKED_UNVERIFIED", "Requested order does not match the verified order ID.")
    return _allow()


def check_record_access(session: CallerSession, shipment: Shipment) -> PolicyDecision:
    """Rule 1b (post-fetch): the record must belong to what the caller verified."""
    if session.verified_order_id == shipment.order_id or session.verified_phone == shipment.phone:
        return _allow()
    return _block("POLICY_BLOCKED_UNVERIFIED", "This order is not linked to the caller's verified identity.")


def check_credit_cap(amount_inr: int, already_credited_inr: int = 0) -> PolicyDecision:
    """Rule 2: autonomous credit is capped at 2000 INR (per request, and cumulative per order)."""
    if amount_inr > AUTONOMOUS_CREDIT_CAP_INR:
        return _block(
            "POLICY_BLOCKED_CREDIT_CAP",
            f"Requested credit of INR {amount_inr} exceeds the autonomous cap of INR {AUTONOMOUS_CREDIT_CAP_INR}.",
            requires_hitl=True,
        )
    if already_credited_inr + amount_inr > AUTONOMOUS_CREDIT_CAP_INR:
        return _block(
            "POLICY_BLOCKED_CREDIT_CAP",
            f"INR {already_credited_inr} already credited on this order; {amount_inr} more would exceed "
            f"the autonomous cap of INR {AUTONOMOUS_CREDIT_CAP_INR}.",
            requires_hitl=True,
        )
    return _allow()


def check_locked_status(status: NormalizedStatus) -> PolicyDecision:
    """Rule 3: no address/slot edits once out for delivery or delivered. Unknown status fails closed."""
    if status in LOCKED_STATUSES:
        return _block(
            "POLICY_BLOCKED_LOCKED_STATUS",
            f"Order is {status.value}; address and slot can no longer be changed.",
        )
    if status is NormalizedStatus.UNKNOWN:
        return _block(
            "POLICY_BLOCKED_UNKNOWN_STATUS",
            "Order status is not recognized, so edits are refused until a human reviews it.",
            requires_hitl=True,
        )
    return _allow()


#: Tools that change something in the ERP. Reads (lookup_order) are never gated by this rule.
CONFIRMATION_REQUIRED_TOOLS = frozenset({"request_credit", "reschedule_slot"})


def check_order_confirmation(
    order_id: str,
    known_order_ids: "set[str] | list[str]",
    stated_now: "list[str] | tuple[str, ...]",
    stated_prev: "list[str] | tuple[str, ...]" = (),
) -> PolicyDecision:
    """Rule 4 (multi-order ambiguity guard): a caller with more than one known/open order must name the
    order a mutating tool acts on, in this utterance or in the turn immediately before it. Pure function:
    the model can propose any order_id, but it cannot make the caller have said it."""
    known = {o.strip().upper() for o in known_order_ids}
    if len(known) <= 1:
        return _allow()
    target = order_id.strip().upper()
    if target in {o.upper() for o in stated_now} or target in {o.upper() for o in stated_prev}:
        return _allow()
    return _block(
        "POLICY_NEEDS_CONFIRMATION",
        f"This caller has {len(known)} orders in context and did not name which one to change. "
        "Ask the caller to say the exact order ID (for example ORD-1234) before doing anything; do not guess.",
    )


# --------------------------------------------------------------------------- executor
class DispatchToolbox:
    """The only way the agent touches the ERP. Gate first, act second, escalate on outage/blocked-HITL."""

    def __init__(self, erp: ERPClient, hitl: HitlStore):
        self.erp = erp
        self.hitl = hitl

    async def _outage(self, exc: UpstreamOutageError, *, order_id: str | None, phone: str | None) -> tuple[PolicyDecision, str]:
        ticket = await self.hitl.escalate(
            reason_code="UPSTREAM_OUTAGE",
            summary=f"ERP unavailable during '{exc.operation}' ({exc.last_error}, {exc.attempts} attempts). "
            "Caller needs manual follow-up.",
            priority="HIGH",
            order_id=order_id,
            caller_phone=phone,
            context={
                **ticket_context.get(),
                "operation": exc.operation,
                "attempts": exc.attempts,
                "last_error": exc.last_error,
                "failed_endpoint": exc.endpoint,
            },
        )
        decision = _block(
            "UPSTREAM_OUTAGE",
            "The order system is temporarily unavailable; a human agent will follow up.",
            requires_hitl=True,
        )
        return decision, ticket.ticket_id

    async def _hitl_for(self, decision: PolicyDecision, *, order_id: str | None, session: CallerSession, ctx: dict) -> str | None:
        if not decision.requires_hitl:
            return None
        ticket = await self.hitl.escalate(
            reason_code=decision.code, summary=decision.reason, priority="HIGH",
            order_id=order_id, caller_phone=session.verified_phone, context={**ticket_context.get(), **ctx},
        )
        return ticket.ticket_id

    async def verify_caller(self, phone: str | None = None, order_id: str | None = None) -> VerifyCallerOutput:
        """Establish a session from claims checked against the ERP. If both are given they must belong together."""
        try:
            order_id = _norm_order_id(order_id) if order_id else None
            norm_phone = normalize_phone(phone) if phone else None
            if (phone and norm_phone is None) or not (order_id or norm_phone):
                return VerifyCallerOutput(
                    decision=_block("POLICY_BLOCKED_UNVERIFIED", "A valid phone number or order ID is required.")
                )
            shipment = await self.erp.get_shipment(order_id) if order_id else None
            phone_orders = await self.erp.find_shipments_by_phone(norm_phone) if norm_phone else []
        except ValueError:
            return VerifyCallerOutput(
                decision=_block("POLICY_BLOCKED_UNVERIFIED", "A valid phone number or order ID is required.")
            )
        except UpstreamOutageError as exc:
            decision, tid = await self._outage(exc, order_id=order_id, phone=normalize_phone(phone))
            return VerifyCallerOutput(decision=decision, ticket_id=tid)

        if order_id and norm_phone:
            if shipment is None or shipment.phone != norm_phone:
                return VerifyCallerOutput(
                    decision=_block("POLICY_BLOCKED_UNVERIFIED", "Phone number and order ID do not match.")
                )
            session = CallerSession(verified_phone=norm_phone, verified_order_id=order_id)
        elif order_id:
            if shipment is None:
                return VerifyCallerOutput(decision=_block("POLICY_BLOCKED_UNVERIFIED", "Order not found."))
            session = CallerSession(verified_order_id=order_id)
        else:
            if not phone_orders:
                return VerifyCallerOutput(
                    decision=_block("POLICY_BLOCKED_UNVERIFIED", "No orders found for that phone number.")
                )
            session = CallerSession(verified_phone=norm_phone)
        open_ids = sorted(s.order_id for s in phone_orders if s.status is not NormalizedStatus.DELV_OK)
        return VerifyCallerOutput(decision=_allow("Caller verified."), session=session, open_order_ids=open_ids)

    async def lookup_order(self, session: CallerSession, args: LookupOrderInput) -> LookupOrderOutput:
        decision = check_lookup_scope(session, args.order_id, args.phone)
        if not decision.allowed:
            return LookupOrderOutput(decision=decision)
        try:
            if args.order_id:
                s = await self.erp.get_shipment(args.order_id)
                found = [s] if s else []
            else:
                found = await self.erp.find_shipments_by_phone(args.phone)
        except UpstreamOutageError as exc:
            d, tid = await self._outage(exc, order_id=args.order_id, phone=session.verified_phone)
            return LookupOrderOutput(decision=d, ticket_id=tid)

        if not found:
            return LookupOrderOutput(decision=_block("ORDER_NOT_FOUND", "No matching order found."))
        for s in found:
            access = check_record_access(session, s)
            if not access.allowed:
                return LookupOrderOutput(decision=access)
        return LookupOrderOutput(decision=decision, orders=[OrderView.from_shipment(s) for s in found])

    async def _owned_shipment(self, session: CallerSession, order_id: str):
        """(shipment, None) if the caller may act on it, else (None, blocking decision). May raise UpstreamOutageError."""
        pre = check_lookup_scope(session, order_id, None)
        if not pre.allowed:
            return None, pre
        s = await self.erp.get_shipment(order_id)
        if s is None:
            return None, _block("ORDER_NOT_FOUND", "No matching order found.")
        access = check_record_access(session, s)
        return (s, None) if access.allowed else (None, access)

    async def reschedule_slot(self, session: CallerSession, args: RescheduleSlotInput) -> RescheduleSlotOutput:
        try:
            s, blocked = await self._owned_shipment(session, args.order_id)
            if blocked:
                return RescheduleSlotOutput(decision=blocked)
            decision = check_locked_status(s.status)
            if not decision.allowed:
                tid = await self._hitl_for(
                    decision, order_id=s.order_id, session=session,
                    ctx={"status": s.status.value, "status_raw": s.status_raw},
                )
                return RescheduleSlotOutput(decision=decision, ticket_id=tid)
            updated = await self.erp.reschedule(
                s.order_id, f"{args.new_date.isoformat()} {args.window}", args.new_address
            )
        except UpstreamOutageError as exc:
            d, tid = await self._outage(exc, order_id=args.order_id, phone=session.verified_phone)
            return RescheduleSlotOutput(decision=d, ticket_id=tid)
        return RescheduleSlotOutput(decision=_allow("Slot updated."), order=OrderView.from_shipment(updated))

    async def request_credit(self, session: CallerSession, args: RequestCreditInput) -> RequestCreditOutput:
        try:
            s, blocked = await self._owned_shipment(session, args.order_id)
            if blocked:
                return RequestCreditOutput(decision=blocked)
            decision = check_credit_cap(args.amount_inr, s.credit_issued_inr)
            if not decision.allowed:
                tid = await self._hitl_for(
                    decision, order_id=s.order_id, session=session,
                    ctx={"requested_inr": args.amount_inr, "already_credited_inr": s.credit_issued_inr,
                         "customer_reason": args.reason},
                )
                return RequestCreditOutput(decision=decision, ticket_id=tid)
            updated = await self.erp.add_credit(s.order_id, args.amount_inr, args.reason)
        except UpstreamOutageError as exc:
            d, tid = await self._outage(exc, order_id=args.order_id, phone=session.verified_phone)
            return RequestCreditOutput(decision=d, ticket_id=tid)
        return RequestCreditOutput(
            decision=_allow("Credit applied."),
            credit_applied_inr=args.amount_inr,
            total_credit_issued_inr=updated.credit_issued_inr,
        )

    async def escalate_human(self, session: CallerSession, args: EscalateHumanInput) -> EscalateHumanOutput:
        ticket = await self.hitl.escalate(
            reason_code="AGENT_REQUESTED", summary=args.reason, priority=args.priority,
            order_id=args.order_id, caller_phone=session.verified_phone, context=dict(ticket_context.get()),
        )
        return EscalateHumanOutput(
            decision=PolicyDecision(allowed=True, code="ESCALATED", reason="Human follow-up ticket opened.", requires_hitl=True),
            ticket_id=ticket.ticket_id,
        )
