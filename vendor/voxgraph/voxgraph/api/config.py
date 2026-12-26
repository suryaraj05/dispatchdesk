"""HTTP endpoints for the /try setup wizard."""

from __future__ import annotations

from typing import Any, Literal, Optional

import httpx
from fastapi import APIRouter
from pydantic import BaseModel, Field

from voxgraph.providers.llm import warm_ollama
from voxgraph.core.runtime_config import apply_runtime_config, reload_voxgraph_globals

router = APIRouter(prefix="/config", tags=["config"])


class ConfigPayload(BaseModel):
    mode: Literal["local", "online"] = "local"
    deepgramApiKey: Optional[str] = None
    googleApiKey: Optional[str] = None
    elevenlabsApiKey: Optional[str] = None
    llmProvider: Optional[Literal["ollama", "gemini"]] = None
    ollamaBaseUrl: str = "http://localhost:11434"
    ollamaModel: str = "qwen2.5:7b"
    ttsProvider: Literal["deepgram", "elevenlabs", "none"] = "deepgram"
    sttOnly: bool = False
    demoMode: bool = True
    saveAudio: bool = False


class CheckResult(BaseModel):
    name: str
    ok: bool
    detail: str


class TestResponse(BaseModel):
    ok: bool
    checks: list[CheckResult]


class ApplyResponse(BaseModel):
    ok: bool
    summary: dict[str, str]


async def _check_deepgram(api_key: str) -> CheckResult:
    if not api_key.strip():
        return CheckResult(name="Deepgram", ok=False, detail="API key is empty")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                "https://api.deepgram.com/v1/projects",
                headers={"Authorization": f"Token {api_key.strip()}"},
            )
        if resp.status_code == 200:
            return CheckResult(name="Deepgram", ok=True, detail="API key accepted")
        return CheckResult(
            name="Deepgram",
            ok=False,
            detail=f"HTTP {resp.status_code}: {resp.text[:120]}",
        )
    except Exception as exc:
        return CheckResult(name="Deepgram", ok=False, detail=str(exc))


async def _check_gemini(api_key: str) -> CheckResult:
    if not api_key.strip():
        return CheckResult(name="Gemini", ok=False, detail="API key is empty")
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://generativelanguage.googleapis.com/v1beta/models"
                f"?key={api_key.strip()}",
            )
        if resp.status_code == 200:
            return CheckResult(name="Gemini", ok=True, detail="API key accepted")
        return CheckResult(
            name="Gemini",
            ok=False,
            detail=f"HTTP {resp.status_code}: {resp.text[:120]}",
        )
    except Exception as exc:
        return CheckResult(name="Gemini", ok=False, detail=str(exc))


async def _check_ollama(base_url: str, model: str) -> CheckResult:
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(url)
        if resp.status_code != 200:
            return CheckResult(
                name="Ollama",
                ok=False,
                detail=f"HTTP {resp.status_code} at {base_url}",
            )
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        if not models:
            return CheckResult(
                name="Ollama",
                ok=False,
                detail="Ollama is running but no models are pulled yet",
            )
        if model not in models and f"{model}:latest" not in models:
            preview = ", ".join(models[:4])
            return CheckResult(
                name="Ollama",
                ok=True,
                detail=f"Server reachable (model {model!r} not found; have: {preview})",
            )
        return CheckResult(name="Ollama", ok=True, detail=f"Model {model} available")
    except Exception as exc:
        return CheckResult(
            name="Ollama",
            ok=False,
            detail=f"Cannot reach {base_url}: {exc}",
        )


async def _check_elevenlabs(api_key: str) -> CheckResult:
    if not api_key.strip():
        return CheckResult(name="ElevenLabs", ok=False, detail="API key is empty")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                "https://api.elevenlabs.io/v1/user",
                headers={"xi-api-key": api_key.strip()},
            )
        if resp.status_code == 200:
            return CheckResult(name="ElevenLabs", ok=True, detail="API key accepted")
        return CheckResult(
            name="ElevenLabs",
            ok=False,
            detail=f"HTTP {resp.status_code}: {resp.text[:120]}",
        )
    except Exception as exc:
        return CheckResult(name="ElevenLabs", ok=False, detail=str(exc))


@router.get("/health")
async def health() -> dict[str, Any]:
    import voxgraph.core.settings as cfg

    return {
        "ok": True,
        "llm": cfg._active_llm,
        "tts": cfg._active_tts,
        "demo_mode": cfg.demo_mode(),
        "stt_only": cfg.stt_only_mode(),
        "save_audio": cfg.save_audio_enabled(),
        "deepgram": bool(cfg.DEEPGRAM_API_KEY),
        "google": bool(cfg.GOOGLE_API_KEY),
    }


@router.post("/test", response_model=TestResponse)
async def test_config(body: ConfigPayload) -> TestResponse:
    import voxgraph.core.settings as cfg

    deepgram_key = (body.deepgramApiKey or "").strip() or (cfg.DEEPGRAM_API_KEY or "")
    google_key = (body.googleApiKey or "").strip() or (cfg.GOOGLE_API_KEY or "")
    eleven_key = (body.elevenlabsApiKey or "").strip() or (cfg.ELEVENLABS_API_KEY or "")

    checks: list[CheckResult] = []

    checks.append(await _check_deepgram(deepgram_key))

    if body.mode == "local" or body.llmProvider == "ollama":
        checks.append(await _check_ollama(body.ollamaBaseUrl, body.ollamaModel))
    else:
        checks.append(await _check_gemini(google_key))

    if body.ttsProvider == "elevenlabs":
        checks.append(await _check_elevenlabs(eleven_key))

    ok = all(c.ok for c in checks)
    return TestResponse(ok=ok, checks=checks)


@router.post("/apply", response_model=ApplyResponse)
async def apply_config(body: ConfigPayload) -> ApplyResponse:
    import voxgraph.core.settings as cfg

    summary = apply_runtime_config(body.model_dump())
    reload_voxgraph_globals()

    if cfg._active_llm == "ollama":
        await warm_ollama(base_url=cfg.OLLAMA_BASE_URL, model=cfg.OLLAMA_MODEL)

    return ApplyResponse(ok=True, summary=summary)
