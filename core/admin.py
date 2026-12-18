"""Optional admin auth + live-config API.

`ADMIN_API_KEY` unset  -> admin routes are open (frictionless local dev).
`ADMIN_API_KEY` set    -> `/config/apply`, `/config/test` and `/chaos` require a matching `X-Admin-Key` header.
The variable is read on every request, so it can be set before start-up (the normal case) without code changes.
"""
from __future__ import annotations

import os
import secrets
from typing import Any, Literal

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel

from core.llm import ensure_voxgraph_importable


def admin_enabled() -> bool:
    return bool(os.getenv("ADMIN_API_KEY"))


def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("ADMIN_API_KEY")
    if expected and not (x_admin_key and secrets.compare_digest(x_admin_key.encode(), expected.encode())):
        raise HTTPException(status_code=401, detail="missing or invalid X-Admin-Key")


class ConfigPatch(BaseModel):
    """Same fields as VoxGraph's wizard payload, but every one is optional: omitted = keep the live value."""

    mode: Literal["local", "online"] | None = None
    llmProvider: Literal["ollama", "gemini"] | None = None
    deepgramApiKey: str | None = None
    googleApiKey: str | None = None
    elevenlabsApiKey: str | None = None
    ollamaBaseUrl: str | None = None
    ollamaModel: str | None = None
    ttsProvider: Literal["deepgram", "elevenlabs", "none"] | None = None
    sttOnly: bool | None = None
    demoMode: bool | None = None
    saveAudio: bool | None = None


def merge_patch(patch: ConfigPatch, current_llm: str) -> dict[str, Any]:
    """Build the payload for VoxGraph's `apply_runtime_config` so that only what the caller sent changes.

    VoxGraph always (re)sets LLM_PROVIDER from `mode`, so `mode`/`llmProvider` must be filled in from the
    live provider when the caller did not send them. Every other omitted field is passed as None, which
    `apply_runtime_config` skips."""
    if patch.llmProvider:
        provider = patch.llmProvider
    elif patch.mode:
        provider = "gemini" if patch.mode == "online" else "ollama"
    else:
        provider = current_llm
    payload = patch.model_dump()
    payload["llmProvider"] = provider
    payload["mode"] = patch.mode or ("online" if provider == "gemini" else "local")
    return payload


def build_router() -> APIRouter:
    ensure_voxgraph_importable()
    from voxgraph.api import config as vox  # noqa: PLC0415 - VoxGraph is imported lazily from VOXGRAPH_PATH
    from voxgraph.core.runtime_config import apply_runtime_config, reload_voxgraph_globals  # noqa: PLC0415
    from voxgraph.providers.llm import warm_ollama  # noqa: PLC0415

    router = APIRouter(prefix="/config", tags=["config"])
    router.add_api_route("/health", vox.health, methods=["GET"])  # read-only, presence flags only, never key material

    @router.post("/test", dependencies=[Depends(require_admin)], response_model=vox.TestResponse)
    async def test_config(body: ConfigPatch):
        """Validate keys / provider with the vendors before applying. Omitted fields use the live config."""
        import voxgraph.core.settings as cfg  # noqa: PLC0415

        merged = merge_patch(body, cfg._active_llm)
        full = vox.ConfigPayload(
            mode=merged["mode"], llmProvider=merged["llmProvider"],
            deepgramApiKey=body.deepgramApiKey, googleApiKey=body.googleApiKey, elevenlabsApiKey=body.elevenlabsApiKey,
            ollamaBaseUrl=body.ollamaBaseUrl or cfg.OLLAMA_BASE_URL, ollamaModel=body.ollamaModel or cfg.OLLAMA_MODEL,
            ttsProvider=body.ttsProvider or ("elevenlabs" if cfg._active_tts == "elevenlabs" else "deepgram"),
        )
        return await vox.test_config(full)

    @router.post("/apply", dependencies=[Depends(require_admin)])
    async def apply_config(body: ConfigPatch):
        """Partial update: only fields present in the body change; everything else keeps its live value."""
        import voxgraph.core.settings as cfg  # noqa: PLC0415

        before = {"llm": cfg._active_llm, "tts": cfg._active_tts}
        sent = sorted(k for k, v in body.model_dump().items() if v is not None)
        summary = apply_runtime_config(merge_patch(body, cfg._active_llm))
        reload_voxgraph_globals()
        warm_error = None
        if cfg._active_llm == "ollama":
            try:
                await warm_ollama(base_url=cfg.OLLAMA_BASE_URL, model=cfg.OLLAMA_MODEL)
            except Exception as exc:  # noqa: BLE001 - warming is best-effort
                warm_error = f"{type(exc).__name__}: {exc}"[:200]
        return {"ok": True, "summary": summary, "changed_fields": sent,
                "before": before, "after": {"llm": cfg._active_llm, "tts": cfg._active_tts}, "ollama_warm_error": warm_error}

    return router


def build_chaos_proxy() -> APIRouter:
    """`GET/POST /chaos` on the DispatchDesk server forwards to the ERP's own /chaos (same body, same admin key),
    so the browser console never needs cross-origin access to port 8001."""
    router = APIRouter(tags=["chaos"], dependencies=[Depends(require_admin)])

    async def _forward(request: Request, method: str, json: dict | None = None):
        erp = request.app.state.erp
        headers = {"X-Admin-Key": request.headers["x-admin-key"]} if request.headers.get("x-admin-key") else {}
        try:
            base = erp._client.base_url
            local = (base.host or "").lower() in {"127.0.0.1", "localhost", "::1"}
            async with httpx.AsyncClient(base_url=base, timeout=5, trust_env=not local) as c:
                resp = await c.request(method, "/chaos", json=json, headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"ERP unreachable: {type(exc).__name__}") from exc
        if resp.status_code >= 400:
            raise HTTPException(resp.status_code, resp.json().get("detail", "ERP error") if resp.content else "ERP error")
        return resp.json()

    @router.get("/chaos")
    async def get_chaos(request: Request):
        return await _forward(request, "GET")

    @router.post("/chaos")
    async def set_chaos(request: Request, body: dict):
        return await _forward(request, "POST", json=body)

    return router
