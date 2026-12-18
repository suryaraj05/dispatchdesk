"""Per-turn wall-clock telemetry (SQLite) + async pub/sub bus feeding the Operator Console.

Every timing is measured with `time.perf_counter()` around the real work. A stage that did not
run in a turn (e.g. no LLM call on a fast path, no STT in text mode) is stored as NULL, never 0.
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

DEFAULT_TELEMETRY_DB = Path(__file__).resolve().parent.parent / "telemetry.db"


# --------------------------------------------------------------------------- timing helper
class Stopwatch:
    """`with Stopwatch() as sw: ...; sw.ms`"""

    ms: float = 0.0

    def __enter__(self) -> "Stopwatch":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.ms = (time.perf_counter() - self._t0) * 1000.0


# --------------------------------------------------------------------------- models
class ToolCallRecord(BaseModel):
    tool: str
    args: dict[str, Any] = {}
    allowed: bool | None = None
    code: str | None = None
    erp_ms: float | None = None
    ticket_id: str | None = None
    error: str | None = None


class TurnRecord(BaseModel):
    session_id: str
    turn_index: int
    ts: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
    phone_masked: str | None = None
    path: str  # human_handoff | smalltalk | llm | outage_handoff | llm_unavailable | llm_loop_exhausted
    utterance: str
    reply: str = ""
    stt_ms: float | None = None
    mnemo_recall_ms: float | None = None
    erp_ms: float | None = None
    llm_ttft_ms: float | None = None
    tts_ttfa_ms: float | None = None
    total_ms: float | None = None
    policy_status: str = "NONE"  # NONE | ALLOWED | <POLICY_BLOCKED_* / UPSTREAM_OUTAGE code>
    recalled_facts: list[str] = []
    tool_calls: list[ToolCallRecord] = []
    id: int | None = None  # telemetry row id once persisted


class Event(BaseModel):
    type: str  # turn | turn.updated | policy.blocked | hitl.ticket | session.started | session.closed
    ts: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
    session_id: str | None = None
    data: dict[str, Any] = {}


# --------------------------------------------------------------------------- store
_COLUMNS = (
    "session_id", "turn_index", "ts", "phone_masked", "path", "utterance", "reply", "stt_ms",
    "mnemo_recall_ms", "erp_ms", "llm_ttft_ms", "tts_ttfa_ms", "total_ms", "policy_status",
    "recalled_facts", "tool_calls",
)
_UPDATABLE = {"stt_ms", "tts_ttfa_ms"}


class TelemetryStore:
    def __init__(self, db_path: str | os.PathLike | None = None):
        self.db_path = str(db_path or os.getenv("TELEMETRY_DB_PATH", DEFAULT_TELEMETRY_DB))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    ts TEXT NOT NULL,
                    phone_masked TEXT,
                    path TEXT NOT NULL,
                    utterance TEXT NOT NULL,
                    reply TEXT NOT NULL,
                    stt_ms REAL, mnemo_recall_ms REAL, erp_ms REAL, llm_ttft_ms REAL, tts_ttfa_ms REAL,
                    total_ms REAL,
                    policy_status TEXT NOT NULL,
                    recalled_facts TEXT NOT NULL,
                    tool_calls TEXT NOT NULL
                )"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, turn_index)")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def record_turn(self, turn: TurnRecord) -> TurnRecord:
        values = (
            turn.session_id, turn.turn_index, turn.ts, turn.phone_masked, turn.path, turn.utterance, turn.reply,
            turn.stt_ms, turn.mnemo_recall_ms, turn.erp_ms, turn.llm_ttft_ms, turn.tts_ttfa_ms, turn.total_ms,
            turn.policy_status, json.dumps(turn.recalled_facts),
            json.dumps([c.model_dump() for c in turn.tool_calls]),
        )
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                f"INSERT INTO turns ({','.join(_COLUMNS)}) VALUES ({','.join('?' * len(_COLUMNS))})", values
            )
        return turn.model_copy(update={"id": cur.lastrowid})

    def update_turn(self, turn_id: int, **fields: float | None) -> None:
        """Late-arriving audio-path timings (stt_ms / tts_ttfa_ms)."""
        bad = set(fields) - _UPDATABLE
        if bad:
            raise ValueError(f"not updatable: {sorted(bad)}")
        if not fields:
            return
        sets = ",".join(f"{k}=?" for k in fields)
        with closing(self._connect()) as conn, conn:
            conn.execute(f"UPDATE turns SET {sets} WHERE id=?", (*fields.values(), turn_id))

    @staticmethod
    def _row_to_turn(r: sqlite3.Row) -> TurnRecord:
        d = dict(r)
        d["recalled_facts"] = json.loads(d["recalled_facts"])
        d["tool_calls"] = json.loads(d["tool_calls"])
        return TurnRecord(**d)

    def get_turns(self, session_id: str | None = None, limit: int = 200) -> list[TurnRecord]:
        q, args = "SELECT * FROM turns", ()
        if session_id:
            q, args = q + " WHERE session_id=?", (session_id,)
        with closing(self._connect()) as conn:
            rows = conn.execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return [self._row_to_turn(r) for r in reversed(rows)]


# --------------------------------------------------------------------------- bus
class Subscription:
    def __init__(self, bus: "EventBus", maxsize: int):
        self._bus = bus
        self.queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        self.dropped = 0

    def _offer(self, event: Event) -> None:
        if self.queue.full():  # slow consumer: drop oldest rather than block the call path
            self.queue.get_nowait()
            self.dropped += 1
        self.queue.put_nowait(event)

    async def get(self) -> Event:
        return await self.queue.get()

    def close(self) -> None:
        self._bus._subs.discard(self)


class EventBus:
    """In-process async pub/sub. `publish` is synchronous and never blocks the voice path."""

    def __init__(self, history: int = 100, subscriber_queue: int = 512):
        self._subs: set[Subscription] = set()
        self._history: deque[Event] = deque(maxlen=history)
        self._subscriber_queue = subscriber_queue

    def publish(self, type: str, data: dict[str, Any] | None = None, session_id: str | None = None) -> Event:
        event = Event(type=type, session_id=session_id, data=data or {})
        self._history.append(event)
        for sub in list(self._subs):
            sub._offer(event)
        return event

    def subscribe(self) -> Subscription:
        sub = Subscription(self, self._subscriber_queue)
        self._subs.add(sub)
        return sub

    @property
    def history(self) -> list[Event]:
        return list(self._history)

    @property
    def subscriber_count(self) -> int:
        return len(self._subs)


# --------------------------------------------------------------------------- operator websocket
router = APIRouter()


@router.websocket("/ws/operator")
async def operator_ws(websocket: WebSocket) -> None:
    """Live feed for the Operator Console: backlog replay, then every event as JSON text frames."""
    bus: EventBus = websocket.app.state.bus
    await websocket.accept()
    sub = bus.subscribe()  # subscribe before replay so nothing is missed in between
    recv: asyncio.Task | None = None
    get: asyncio.Task | None = None
    try:
        backlog = bus.history
        replayed = {id(e) for e in backlog}
        for event in backlog:
            await websocket.send_text(event.model_dump_json())
        recv = asyncio.create_task(websocket.receive_text())  # also detects client disconnect
        while True:
            get = asyncio.create_task(sub.get())
            await asyncio.wait({get, recv}, return_when=asyncio.FIRST_COMPLETED)
            if recv.done():
                recv.result()  # raises WebSocketDisconnect when the client leaves; other frames are ignored
                recv = asyncio.create_task(websocket.receive_text())
            if get.done():
                event = get.result()
                if id(event) not in replayed:
                    await websocket.send_text(event.model_dump_json())
            else:
                get.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        for t in (recv, get):
            if t is not None and not t.done():
                t.cancel()
        sub.close()
