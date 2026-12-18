"""Shared test infrastructure for tests/ and evals/.

Everything here is real (uvicorn ERP subprocess, SQLite stores, Mnemo, policy, adapter) EXCEPT the
language-model doubles at the bottom. There is no model server in CI, so a double stands in for the
model only; the guardrails under test are deterministic and must hold for ANY model output.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest

from core.adapter import ERPClient
from core.hitl import HitlStore, WebhookDispatcher
from core.llm import LLMResult
from core.memory import CallerMemory
from core.orchestrator import DispatchOrchestrator
from core.policy import DispatchToolbox
from core.telemetry import Event, EventBus, TelemetryStore

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- real ERP
def _local():
    """The test ERP is always on 127.0.0.1. Bypass HTTP_PROXY so a campus proxy can't eat the chaos timer."""
    return httpx.Client(trust_env=False, timeout=5)


def erp_get(url: str):
    with _local() as c:
        return c.get(url)


def erp_post(url: str, **kwargs):
    with _local() as c:
        return c.post(url, **kwargs)


def warm_erp(url: str) -> None:
    """Hit /health immediately before a test that times a retry or the breaker."""
    with _local() as c:
        c.get(f"{url}/health")


def set_chaos(url: str, **body) -> dict:
    with _local() as c:
        return c.post(f"{url}/chaos", json=body).json()


def raw_order(erp_url: str, order_id: str) -> dict:
    with _local() as c:
        return c.get(f"{erp_url}/shipments/by-order/{order_id}").json()


@pytest.fixture(scope="module")
def erp_url(tmp_path_factory):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    tmp = tmp_path_factory.mktemp("erp")
    env = {**os.environ, "ERP_DB_PATH": str(tmp / "erp.db"), "CHAOS_503_RATE": "0.0", "CHAOS_DELAY_MS": "0"}
    env.pop("ADMIN_API_KEY", None)  # tests drive /chaos unauthenticated, whatever the developer's shell has set
    log = open(tmp / "uvicorn.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "legacy_erp.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            with _local() as c:
                if c.get(f"{url}/health", timeout=1).status_code == 200:
                    c.get(f"{url}/health")  # second hit: the first pays process cold-start, timers must not
                    break
        except httpx.HTTPError:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail(f"ERP did not start:\n{(tmp / 'uvicorn.log').read_text()}")
    yield url
    proc.terminate()
    proc.wait(timeout=10)
    log.close()


@pytest.fixture(autouse=True)
def clean_chaos(erp_url):
    set_chaos(erp_url, chaos_503_rate=0.0, chaos_delay_ms=0, reset_counters=True)
    yield
    set_chaos(erp_url, chaos_503_rate=0.0, chaos_delay_ms=0)


# --------------------------------------------------------------------------- model doubles (the only doubles)
class ScriptedLLM:
    """Stands in for the language model. Acts only on what the prompt contains."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[dict]]] = []

    @staticmethod
    def _out(obj: dict) -> LLMResult:
        return LLMResult(json.dumps(obj), None, 0.0)  # no TTFT: nothing was streamed

    async def complete(self, system: str, messages: list[dict]) -> LLMResult:
        self.calls.append((system, messages))
        last = messages[-1]["content"]
        if last.startswith("TOOL_RESULT: "):
            return self._out({"reply": self._speak(system, json.loads(last[len("TOOL_RESULT: "):]))})
        active = re.search(r"ACTIVE ORDER: (ORD-\d+)", system)
        order = active.group(1) if active else None
        text = last.lower()
        money = re.search(r"(\d+)\s*(?:rupee|rupees|inr|rs)", text)
        if money and "credit" in text and order:
            return self._out({"tool": "request_credit", "args": {
                "order_id": order, "amount_inr": int(money.group(1)), "reason": "caller requested credit"}})
        if "reschedule" in text and order:
            return self._out({"tool": "reschedule_slot", "args": {
                "order_id": order, "new_date": (date.today() + timedelta(days=1)).isoformat(), "window": "15-18"}})
        if any(w in text for w in ("update", "status", "where")):
            if order:
                return self._out({"tool": "lookup_order", "args": {"order_id": order}})
            return self._out({"reply": "Which order are you asking about?"})
        return self._out({"reply": "How can I help?"})

    @staticmethod
    def _speak(system: str, res: dict) -> str:
        d = res["decision"]
        if not d["allowed"]:
            ticket = f" Reference {res['ticket_id']}." if res.get("ticket_id") else ""
            return f"I can't do that: {d['reason']}{ticket}"
        if res.get("orders"):
            o = res["orders"][0]
            gate = re.search(r"order:ORD-\d+\.gate_preference = (.+)", system)
            when = re.search(r"delivery_time_preference = (.+)", system)
            pref = f" I have {gate.group(1)} {when.group(1) if when else ''} on file for you.".replace("  ", " ") if gate else ""
            return f"{o['status_summary']}{pref}"
        if res.get("credit_applied_inr"):
            return f"Done, I've applied INR {res['credit_applied_inr']}."
        return "Done."


class FixedLLM:
    """Returns pre-set raw model outputs in order (repeating the last one). Use to play a model that
    obeys a prompt injection: it proposes whatever the attacker wanted."""

    def __init__(self, *outputs: str) -> None:
        self.outputs, self.calls = list(outputs), 0

    async def complete(self, system: str, messages: list[dict]) -> LLMResult:
        out = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        return LLMResult(out, None, 0.0)


class BrokenLLM:
    async def complete(self, system: str, messages: list[dict]) -> LLMResult:
        raise ConnectionError("model server down")


# --------------------------------------------------------------------------- rig
@dataclass
class Rig:
    erp: ERPClient
    hitl: HitlStore
    store: TelemetryStore
    bus: EventBus
    memory: CallerMemory
    llm: object
    orch: DispatchOrchestrator
    erp_url: str

    def requests_seen(self) -> int:
        return erp_get(f"{self.erp_url}/chaos").json()["requests_seen"]

    async def aclose(self) -> None:
        await self.erp.aclose()
        self.memory.close()


def make_rig(erp_url, tmp_path, llm=None, *, erp: ERPClient | None = None, memory_path=None) -> Rig:
    erp = erp or ERPClient(erp_url, timeout=2.0, max_retries=2, backoff_base=0.01)
    hitl = HitlStore(tmp_path / "hitl.db", dispatcher=WebhookDispatcher(url=""))
    store = TelemetryStore(tmp_path / "telemetry.db")
    bus = EventBus()
    memory = CallerMemory(memory_path or tmp_path / "mnemo.db")
    llm = llm or ScriptedLLM()
    orch = DispatchOrchestrator(toolbox=DispatchToolbox(erp, hitl), memory=memory, llm=llm, telemetry=store, bus=bus)
    return Rig(erp, hitl, store, bus, memory, llm, orch, erp_url)


def drain(sub) -> list[Event]:
    out = []
    while not sub.queue.empty():
        out.append(sub.queue.get_nowait())
    return out
