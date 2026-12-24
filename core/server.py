"""DispatchDesk voice server.  Run:  uvicorn core.server:app --port 8000

  WS   /audio?phone=<caller number>      VoxGraph audio loop wired to the orchestrator
  WS   /ws/operator                      live Operator Console feed (turns, POLICY_BLOCKED, HITL tickets)
  POST /sessions                         text-driven call session (same orchestrator as /audio)
  POST /sessions/{id}/turns              one caller utterance -> reply + measured turn record
  DELETE /sessions/{id}                  close session (writes extracted facts back to Mnemo)
  GET  /telemetry/turns, /tickets        persisted per-turn timings (telemetry.db) / HITL tickets (hitl.db)
  POST /tickets/{id}/resolve             mark an OPEN HITL ticket RESOLVED
  POST /config/apply, /config/test       runtime key/provider rotation; PARTIAL update (omitted fields keep live values)
  GET  /config/health                    which providers/keys are present (never the keys)
  GET/POST /chaos                        proxy to the legacy ERP's fault-injection endpoint
  GET  /console                          Operator Console (single page, zero build)
  GET/POST /voice/caller                 caller number the next /audio connection is bound to
  /try                                   VoxGraph's browser mic client, talking to this server's /audio
  GET  /health                           liveness, LLM in use, ERP circuit-breaker state, admin_auth flag
  GET  /healthz                          Cloud Run probe: {"status":"ok"}, no external calls
  GET  /evals, /demo                     read-only eval showcase (evals/latest_results.json)
  GET  /fde/{doc}                        FDE markdown: scoping_doc.md, runbook.md, postmortem.md

Auth: if ADMIN_API_KEY is set, /config/apply, /config/test and /chaos require the X-Admin-Key header. Every
other route (sessions, tickets, /ws/operator, /audio, /console) is unauthenticated: bind to localhost or put
the service behind your own auth before exposing it.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import admin, showcase, telemetry, voice_gateway
from core.adapter import ERPClient
from core.hitl import HitlStore
from core.llm import MissingVoxGraphLLM, VoxGraphLLM, ensure_voxgraph_importable, voxgraph_available
from core.memory import CallerMemory
from core.orchestrator import DispatchOrchestrator, mask_phone
from core.policy import DispatchToolbox
from core.telemetry import EventBus, TelemetryStore


class VoiceCaller(BaseModel):
    phone: str | None = None


def build_orchestrator(
    *, erp: ERPClient, hitl: HitlStore, memory: CallerMemory, llm, store: TelemetryStore, bus: EventBus, **kw
) -> DispatchOrchestrator:
    return DispatchOrchestrator(
        toolbox=DispatchToolbox(erp, hitl), memory=memory, llm=llm, telemetry=store, bus=bus, **kw
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    erp, hitl, store, bus = ERPClient(), HitlStore(), TelemetryStore(), EventBus()
    memory = CallerMemory()
    app.state.bus, app.state.telemetry, app.state.hitl, app.state.erp = bus, store, hitl, erp
    app.state.sessions = {}
    llm = VoxGraphLLM() if voxgraph_available() else MissingVoxGraphLLM()
    app.state.orchestrator = build_orchestrator(
        erp=erp, hitl=hitl, memory=memory, llm=llm, store=store, bus=bus
    )
    if voxgraph_available():
        voice_gateway.install()
    try:
        yield
    finally:
        voice_gateway.uninstall()
        await erp.aclose()
        memory.close()


class OpenSession(BaseModel):
    phone: str | None = None


class TurnIn(BaseModel):
    utterance: str = Field(min_length=1, max_length=2000)


def create_app() -> FastAPI:
    vox_root = ensure_voxgraph_importable() if voxgraph_available() else None

    app = FastAPI(title="DispatchDesk", lifespan=lifespan)
    app.include_router(telemetry.router)
    if vox_root is not None:
        app.include_router(admin.build_router())  # /config/health|test|apply (partial-update apply, optional admin key)
    app.include_router(admin.build_chaos_proxy())  # /chaos -> legacy ERP (optional admin key)
    if vox_root is not None:
        app.websocket("/audio")(voice_gateway.audio_gateway)
    app.state.voice_phone = None  # default caller number for /audio connections that send no ?phone=

    @app.get("/console", include_in_schema=False)
    def console():
        return FileResponse(Path(__file__).with_name("console.html"), headers={"Cache-Control": "no-store"})

    @app.get("/voice/caller")
    def get_voice_caller():
        return {"phone": app.state.voice_phone}

    @app.post("/voice/caller")
    def set_voice_caller(body: VoiceCaller):
        """Which caller number the next /audio connection is bound to (VoxGraph's mic page sends no ?phone=)."""
        app.state.voice_phone = body.phone or None
        return {"phone": app.state.voice_phone}

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/evals", status_code=302)

    @app.get("/healthz")
    def healthz():
        return showcase.healthz_response()

    @app.get("/evals", include_in_schema=False)
    @app.get("/demo", include_in_schema=False)
    def evals_page():
        return showcase.evals_response()

    @app.get("/fde/{name}", include_in_schema=False)
    def fde_doc(name: str):
        return showcase.doc_response(name)

    @app.get("/health")
    def health():
        llm = app.state.orchestrator.llm
        return {
            "ok": True,
            "admin_auth": admin.admin_enabled(),
            "llm": llm.describe() if hasattr(llm, "describe") else type(llm).__name__,
            "erp_circuit": app.state.erp.breaker.state,
            "operators_connected": app.state.bus.subscriber_count,
        }

    @app.get("/telemetry/turns")
    def turns(session_id: str | None = None, limit: int = 100):
        return [t.model_dump() for t in app.state.telemetry.get_turns(session_id, limit)]

    @app.get("/tickets")
    def tickets(status: str | None = None):
        return [t.model_dump() for t in app.state.hitl.list_tickets(status if status in ("OPEN", "RESOLVED") else None)]

    @app.post("/tickets/{ticket_id}/resolve")
    def resolve_ticket(ticket_id: str):
        if not app.state.hitl.resolve_ticket(ticket_id):
            raise HTTPException(404, "no such OPEN ticket")
        return {"ticket_id": ticket_id, "status": "RESOLVED"}

    @app.post("/sessions")
    async def open_session(body: OpenSession):
        s = await app.state.orchestrator.start_session(body.phone)
        app.state.sessions[s.session_id] = s
        return {
            "session_id": s.session_id,
            "phone_masked": mask_phone(s.phone),
            "verified": s.caller.model_dump(),
            "recalled_facts": s.recalled.rendered(),
        }

    @app.post("/sessions/{session_id}/turns")
    async def session_turn(session_id: str, body: TurnIn):
        s = app.state.sessions.get(session_id)
        if s is None:
            raise HTTPException(404, "unknown session")
        result = await app.state.orchestrator.handle_turn(s, body.utterance)
        return {"reply": result.reply, "handoff": result.handoff, "turn": result.turn.model_dump()}

    @app.delete("/sessions/{session_id}")
    async def close_session(session_id: str):
        s = app.state.sessions.pop(session_id, None)
        if s is None:
            raise HTTPException(404, "unknown session")
        summary = await app.state.orchestrator.close_session(s)
        return {"facts_written": summary.written, "mnemo_write_ms": summary.write_ms}

    # VoxGraph's own browser mic client (a built SPA that opens ws://<this host>/audio). Served here so a real
    # Deepgram voice call with barge-in can be tried against DispatchDesk without running VoxGraph's server.
    if vox_root is not None:
        voxgraph_static = vox_root / "static"
        if (voxgraph_static / "index.html").is_file():
            app.mount("/try", StaticFiles(directory=voxgraph_static, html=True), name="voxgraph-voice-client")

    return app


app = create_app()
