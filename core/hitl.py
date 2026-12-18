"""Human-in-the-Loop escalation tickets (SQLite) + optional Slack/Discord webhook."""
from __future__ import annotations

import inspect
import json
import logging
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

import httpx
from pydantic import BaseModel

logger = logging.getLogger(__name__)

DEFAULT_HITL_DB = Path(__file__).resolve().parent.parent / "hitl.db"

Priority = Literal["LOW", "MEDIUM", "HIGH"]


class EscalationTicket(BaseModel):
    ticket_id: str
    created_at: str
    status: Literal["OPEN", "RESOLVED"]
    priority: Priority
    reason_code: str
    summary: str
    order_id: str | None = None
    caller_phone: str | None = None
    context: dict[str, Any] = {}
    webhook_status: str = "NOT_CONFIGURED"


class WebhookDispatcher:
    """Posts a ticket notification to Slack or Discord. Never raises: failures are reported as a status string."""

    def __init__(self, url: str | None = None, *, timeout: float = 3.0, client: httpx.AsyncClient | None = None):
        self.url = url if url is not None else os.getenv("HITL_WEBHOOK_URL")
        self.timeout = timeout
        self._client = client

    @property
    def configured(self) -> bool:
        return bool(self.url)

    @staticmethod
    def format_message(t: EscalationTicket) -> str:
        phone = f"******{t.caller_phone[-4:]}" if t.caller_phone else "n/a"
        return (
            f"[{t.priority}] DispatchDesk escalation {t.ticket_id}\n"
            f"Reason: {t.reason_code}\nOrder: {t.order_id or 'n/a'} | Caller: {phone}\n{t.summary}"
        )

    async def dispatch(self, ticket: EscalationTicket) -> str:
        if not self.configured:
            return "NOT_CONFIGURED"
        text = self.format_message(ticket)
        payload = {"content": text} if "discord" in self.url else {"text": text}
        try:
            if self._client is not None:
                resp = await self._client.post(self.url, json=payload, timeout=self.timeout)
            else:
                async with httpx.AsyncClient(timeout=self.timeout) as c:
                    resp = await c.post(self.url, json=payload)
            return "SENT" if resp.status_code < 300 else f"FAILED:HTTP_{resp.status_code}"
        except Exception as exc:  # noqa: BLE001 - escalation must never fail because chat is down
            return f"FAILED:{type(exc).__name__}"


class HitlStore:
    def __init__(self, db_path: str | os.PathLike | None = None, dispatcher: WebhookDispatcher | None = None):
        self.db_path = str(db_path or os.getenv("HITL_DB_PATH", DEFAULT_HITL_DB))
        self.dispatcher = dispatcher if dispatcher is not None else WebhookDispatcher()
        self._listeners: list[Callable[[EscalationTicket], Awaitable[None] | None]] = []
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS escalation_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    order_id TEXT,
                    caller_phone TEXT,
                    context TEXT NOT NULL,
                    webhook_status TEXT NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _to_ticket(r: sqlite3.Row) -> EscalationTicket:
        d = dict(r)
        d["context"] = json.loads(d["context"])
        return EscalationTicket(**d)

    def create_ticket(
        self,
        *,
        reason_code: str,
        summary: str,
        priority: Priority = "MEDIUM",
        order_id: str | None = None,
        caller_phone: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> EscalationTicket:
        ticket = EscalationTicket(
            ticket_id=f"HITL-{uuid.uuid4().hex[:8].upper()}",
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            status="OPEN",
            priority=priority,
            reason_code=reason_code,
            summary=summary,
            order_id=order_id,
            caller_phone=caller_phone,
            context=context or {},
            webhook_status="NOT_CONFIGURED" if not self.dispatcher.configured else "PENDING",
        )
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO escalation_tickets VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    ticket.ticket_id, ticket.created_at, ticket.status, ticket.priority, ticket.reason_code,
                    ticket.summary, ticket.order_id, ticket.caller_phone, json.dumps(ticket.context),
                    ticket.webhook_status,
                ),
            )
        return ticket

    def add_listener(self, listener: Callable[[EscalationTicket], Awaitable[None] | None]) -> None:
        """Register a callback invoked for every ticket created via `escalate` (e.g. the operator event bus)."""
        self._listeners.append(listener)

    async def escalate(self, **kwargs) -> EscalationTicket:
        """Persist the ticket first (source of truth), then best-effort notify chat and listeners."""
        ticket = self.create_ticket(**kwargs)
        if self.dispatcher.configured:
            status = await self.dispatcher.dispatch(ticket)
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    "UPDATE escalation_tickets SET webhook_status=? WHERE ticket_id=?",
                    (status, ticket.ticket_id),
                )
            ticket = ticket.model_copy(update={"webhook_status": status})
        for listener in self._listeners:
            try:
                result = listener(ticket)
                if inspect.isawaitable(result):
                    await result
            except Exception:  # noqa: BLE001 - a broken subscriber must never lose a ticket
                logger.exception("HITL listener failed")
        return ticket

    def get_ticket(self, ticket_id: str) -> EscalationTicket | None:
        with closing(self._connect()) as conn:
            r = conn.execute("SELECT * FROM escalation_tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
        return self._to_ticket(r) if r else None

    def list_tickets(self, status: Literal["OPEN", "RESOLVED"] | None = None) -> list[EscalationTicket]:
        q, args = "SELECT * FROM escalation_tickets", ()
        if status:
            q, args = q + " WHERE status=?", (status,)
        with closing(self._connect()) as conn:
            rows = conn.execute(q + " ORDER BY created_at, ticket_id", args).fetchall()
        return [self._to_ticket(r) for r in rows]

    def resolve_ticket(self, ticket_id: str) -> bool:
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE escalation_tickets SET status='RESOLVED' WHERE ticket_id=? AND status='OPEN'",
                (ticket_id,),
            )
        return cur.rowcount == 1
