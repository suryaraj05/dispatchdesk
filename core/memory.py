"""Caller memory on top of the real `mnemo` library (editable install of orbit-mnemo).

Why tier-level APIs instead of `Mnemo.recall()/remember()`:
  * `Mnemo.recall(query)` searches ALL stored items with no scoping, which would leak one
    caller's memory to another. Mnemo's backends support exact-match metadata filters, so we
    recall per caller via `SemanticMemory.recall_facts(entity=...)` and
    `EpisodicMemory.recall_recent(filters={"caller": ...})`.
  * `Mnemo.remember()` runs L0/L1 extraction into one shared "user" entity. We write
    caller-scoped entities (`caller:<10-digit phone>`, `order:<ORD-id>`) ourselves, and reuse
    Mnemo's own `extract_l0` for name/email/location.

Mnemo's SQLiteBackend uses one sqlite3 connection bound to its creating thread, so all calls
here are synchronous and must run on the event-loop thread (they take ~1 ms at this scale).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from mnemo import HashEmbedder, MemoryPolicy, MemoryTier, Mnemo, SQLiteBackend, extract_l0

DEFAULT_MNEMO_DB = Path(__file__).resolve().parent.parent / "mnemo.db"
MAX_ORDERS_RECALLED = 5

CALLER_PREFIX = "caller:"
ORDER_PREFIX = "order:"


def caller_entity(phone: str) -> str:
    return f"{CALLER_PREFIX}{phone}"


def order_entity(order_id: str) -> str:
    return f"{ORDER_PREFIX}{order_id}"


# --------------------------------------------------------------------------- recalled context
@dataclass
class RecalledFact:
    entity: str
    predicate: str
    value: str

    def render(self) -> str:
        return f"{self.entity}.{self.predicate} = {self.value}"


@dataclass
class RecalledContext:
    facts: list[RecalledFact] = field(default_factory=list)
    recent_utterances: list[str] = field(default_factory=list)

    def get(self, entity: str, predicate: str) -> str | None:
        return next((f.value for f in self.facts if f.entity == entity and f.predicate == predicate), None)

    @property
    def known_order_ids(self) -> list[str]:
        raw = self.get_any("known_order_ids")
        return [o for o in raw.split(",") if o] if raw else []

    @property
    def last_order_id(self) -> str | None:
        return self.get_any("last_order_id")

    def get_any(self, predicate: str) -> str | None:
        return next((f.value for f in self.facts if f.predicate == predicate), None)

    def rendered(self) -> list[str]:
        """Facts as strings, also the exact `recalled_facts` telemetry payload."""
        return [f.render() for f in self.facts]


# --------------------------------------------------------------------------- deterministic session-close extraction
_GATE = re.compile(r"\bgate\s*(?:no\.?\s*|number\s*|#\s*)?(\d{1,2}|(?-i:[A-F]))\b", re.I)
_TIME_REL = re.compile(
    r"(?:\b(?P<rel>after|beyond|before)\s+|(?P<sym>[<>])\s*)(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>a\.?m\.?|p\.?m\.?)?"
    r"(?!\s*(?:days?|hours?|hrs?|times?|weeks?|attempts?|orders?|calls?|\d))",
    re.I,
)
_FRUSTRATION = re.compile(
    r"\b(frustrat\w*|angry|furious|fed up|third time|second time|again and again|ridiculous|unacceptable|"
    r"useless|terrible|worst|waste of time|still not|nobody (?:called|came))\b",
    re.I,
)


def extract_gate(text: str) -> str | None:
    m = _GATE.search(text)
    return f"Gate {m.group(1).upper()}" if m else None


def extract_time_pref(text: str) -> str | None:
    """'after 6 pm' / '> 6 PM' / 'before 10' -> 'after 6 PM'. Hours 1-11 without am/pm are read as PM
    for 'after' and AM for 'before' (delivery-hours assumption)."""
    m = _TIME_REL.search(text)
    if not m:
        return None
    hour = int(m.group("h"))
    rel = (m.group("rel") or m.group("sym")).lower()
    word = "before" if rel in ("before", "<") else "after"
    ap = (m.group("ap") or "").replace(".", "").upper()
    if 13 <= hour <= 23 and not ap:  # 24-hour clock
        hour, ap = hour - 12, "PM"
    if not 1 <= hour <= 12:
        return None
    ap = ap or ("AM" if word == "before" else "PM")
    minutes = f":{m.group('m')}" if m.group("m") else ""
    return f"{word} {hour}{minutes} {ap}"


def extract_frustration(text: str) -> str | None:
    m = _FRUSTRATION.search(text)
    return m.group(1).lower() if m else None


@dataclass
class SessionFacts:
    """Structured facts extracted from one finished call."""

    caller: dict[str, str] = field(default_factory=dict)  # predicate -> value on caller:<phone>
    orders: dict[str, dict[str, str]] = field(default_factory=dict)  # order_id -> predicate -> value

    def is_empty(self) -> bool:
        return not self.caller and not any(self.orders.values())


# --------------------------------------------------------------------------- memory service
class CallerMemory:
    def __init__(self, db_path: str | Path | None = None, mnemo: Mnemo | None = None):
        if mnemo is None:
            self._backend = SQLiteBackend(db_path or os.getenv("MNEMO_DB_PATH") or DEFAULT_MNEMO_DB)
            mnemo = Mnemo(self._backend, MemoryPolicy())
        else:
            self._backend = getattr(mnemo, "_backend")
        self.mnemo = mnemo
        self._resume_key_counters()

    def _resume_key_counters(self) -> None:
        """Mnemo's tiers number new keys from 0 on every construction (`evt_1`, `fact_1`, ...) and its
        SQLite backend upserts on (tier, key), so a restarted process would silently overwrite old
        memories. Resume numbering past what is already stored. (Touches private counters; the proper
        fix belongs upstream in mnemo.)"""
        for tier_obj, tier, prefix in (
            (self.mnemo.episodic, MemoryTier.EPISODIC, "evt_"),
            (self.mnemo.semantic, MemoryTier.SEMANTIC, "fact_"),
        ):
            nums = [
                int(i.key[len(prefix):])
                for i in self._backend.list(tier, {})
                if i.key.startswith(prefix) and i.key[len(prefix):].isdigit()
            ]
            tier_obj._counter = max([getattr(tier_obj, "_counter", 0), *nums])

    def close(self) -> None:
        close = getattr(self._backend, "close", None)
        if close:
            close()

    # ---- recall -----------------------------------------------------------------------------
    def recall(self, phone: str | None, extra_order_ids: list[str] | None = None) -> RecalledContext:
        """Prior semantic (entity-state) facts + recent episodic utterances for this caller only."""
        ctx = RecalledContext()
        if not phone:
            return ctx
        sem = self.mnemo.semantic
        for item in sem.recall_facts(entity=caller_entity(phone)):
            ctx.facts.append(RecalledFact(item.metadata["entity"], item.metadata["predicate"], str(item.value)))
        order_ids: list[str] = []
        for oid in [ctx.last_order_id, *ctx.known_order_ids, *(extra_order_ids or [])]:
            if oid and oid not in order_ids:
                order_ids.append(oid)
        for oid in order_ids[:MAX_ORDERS_RECALLED]:
            for item in sem.recall_facts(entity=order_entity(oid)):
                ctx.facts.append(RecalledFact(item.metadata["entity"], item.metadata["predicate"], str(item.value)))
        for ev in self.mnemo.episodic.recall_recent(3, filters={"caller": phone}):
            ctx.recent_utterances.append(str(ev.value))
        return ctx

    def recall_orders(self, order_ids: list[str]) -> list[RecalledFact]:
        facts: list[RecalledFact] = []
        for oid in order_ids:
            for item in self.mnemo.semantic.recall_facts(entity=order_entity(oid)):
                facts.append(RecalledFact(item.metadata["entity"], item.metadata["predicate"], str(item.value)))
        return facts

    # ---- write ------------------------------------------------------------------------------
    def record_utterance(self, phone: str | None, session_id: str, text: str, order_id: str | None) -> None:
        """Verbatim caller utterance into Mnemo's episodic tier, scoped to the caller."""
        if not phone:
            return
        meta = {"caller": phone, "session_id": session_id}
        if order_id:
            meta["order_id"] = order_id
        self.mnemo.episodic.record(text, "caller", scope=caller_entity(phone), metadata=meta, embedder=HashEmbedder())

    def extract_session_facts(
        self,
        utterances: list[str],
        *,
        active_order_id: str | None,
        order_ids_seen: list[str],
        prior: RecalledContext | None = None,
        last_status: tuple[str, str] | None = None,
    ) -> SessionFacts:
        """Deterministic extraction (no LLM): gate / time preference, frustration, name/email/location,
        order ids. Per-order preferences attach to the active order when there is one."""
        facts = SessionFacts()
        today = datetime.now(timezone.utc).date().isoformat()
        gate = time_pref = frustration = None
        for text in utterances:  # later utterances win
            gate = extract_gate(text) or gate
            time_pref = extract_time_pref(text) or time_pref
            frustration = extract_frustration(text) or frustration
            for f in extract_l0(text, default_entity=""):
                if f.predicate in ("name", "email", "location"):
                    facts.caller[f.predicate] = f.value

        if frustration:
            about = f" about {active_order_id}" if active_order_id else ""
            facts.caller["prior_frustration"] = f"caller sounded frustrated ('{frustration}'){about} on {today}"

        pref_target = active_order_id or (order_ids_seen[-1] if order_ids_seen else None)
        if pref_target:
            o = facts.orders.setdefault(pref_target, {})
            if gate:
                o["gate_preference"] = gate
            if time_pref:
                o["delivery_time_preference"] = time_pref
            if last_status and last_status[0] == pref_target:
                o["last_seen_status"] = f"{last_status[1]} (as of {today}; re-check ERP)"
        elif gate or time_pref:  # no order context: keep on the caller so it is not lost
            if gate:
                facts.caller["gate_preference"] = gate
            if time_pref:
                facts.caller["delivery_time_preference"] = time_pref

        known = list(prior.known_order_ids) if prior else []
        for oid in order_ids_seen:
            if oid not in known:
                known.append(oid)
        if known:
            facts.caller["known_order_ids"] = ",".join(known)
        focus = active_order_id or (order_ids_seen[-1] if order_ids_seen else None)
        if focus:
            facts.caller["last_order_id"] = focus
        return facts

    def write_session_facts(self, phone: str | None, session_id: str, facts: SessionFacts) -> list[str]:
        """Persist to Mnemo's semantic tier (bi-temporal upsert: a changed value closes the old row)."""
        if not phone or facts.is_empty():
            return []
        written: list[str] = []
        source = f"dispatchdesk:session_close:{session_id}"
        sem = self.mnemo.semantic
        for pred, value in facts.caller.items():
            sem.store_fact(caller_entity(phone), pred, value, source)
            written.append(f"{caller_entity(phone)}.{pred} = {value}")
        for oid, preds in facts.orders.items():
            for pred, value in preds.items():
                sem.store_fact(order_entity(oid), pred, value, source)
                written.append(f"{order_entity(oid)}.{pred} = {value}")
        return written
