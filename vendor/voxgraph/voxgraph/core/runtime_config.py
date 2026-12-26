"""Apply runtime configuration from the web setup wizard (single-user local demo)."""

from __future__ import annotations

import os
from typing import Any, Optional

from voxgraph.core import settings


def _bool_env(value: bool) -> str:
    return "1" if value else "0"


def apply_runtime_config(payload: dict[str, Any]) -> dict[str, str]:
    """
    Update os.environ and return a summary of active settings (no secrets).

    Call settings.reload() after this to refresh in-memory config.
    """
    summary: dict[str, str] = {}

    mode = (payload.get("mode") or "local").strip().lower()
    if mode == "online":
        os.environ["LLM_PROVIDER"] = "gemini"
        summary["llm"] = "gemini"
    else:
        os.environ["LLM_PROVIDER"] = "ollama"
        summary["llm"] = "ollama"

    if payload.get("llmProvider"):
        provider = str(payload["llmProvider"]).strip().lower()
        os.environ["LLM_PROVIDER"] = provider
        summary["llm"] = provider

    key_fields = {
        "deepgramApiKey": "DEEPGRAM_API_KEY",
        "googleApiKey": "GOOGLE_API_KEY",
        "elevenlabsApiKey": "ELEVENLABS_API_KEY",
    }
    for json_key, env_key in key_fields.items():
        value = payload.get(json_key)
        if value is not None and str(value).strip():
            os.environ[env_key] = str(value).strip()

    if payload.get("ollamaBaseUrl"):
        os.environ["OLLAMA_BASE_URL"] = str(payload["ollamaBaseUrl"]).strip()
    if payload.get("ollamaModel"):
        os.environ["OLLAMA_MODEL"] = str(payload["ollamaModel"]).strip()

    if payload.get("ttsProvider"):
        os.environ["TTS_PROVIDER"] = str(payload["ttsProvider"]).strip().lower()

    for json_key, env_key in (
        ("sttOnly", "STT_ONLY"),
        ("demoMode", "DEMO_MODE"),
        ("saveAudio", "SAVE_AUDIO"),
    ):
        if json_key in payload and payload[json_key] is not None:
            os.environ[env_key] = _bool_env(bool(payload[json_key]))

    summary["tts"] = os.getenv("TTS_PROVIDER", "deepgram")
    summary["demo_mode"] = os.getenv("DEMO_MODE", "0")
    summary["stt_only"] = os.getenv("STT_ONLY", "0")
    summary["save_audio"] = os.getenv("SAVE_AUDIO", "0")
    summary["deepgram"] = "set" if os.getenv("DEEPGRAM_API_KEY") else "missing"
    summary["google"] = "set" if os.getenv("GOOGLE_API_KEY") else "missing"
    return summary


def reload_voxgraph_globals(_voxgraph_module=None) -> None:
    """Refresh settings after apply_runtime_config."""
    settings.reload()

    # Keep voxgraph.py re-exports in sync when callers pass the module.
    if _voxgraph_module is not None:
        mod = _voxgraph_module
        mod.GOOGLE_API_KEY = settings.GOOGLE_API_KEY
        mod.DEEPGRAM_API_KEY = settings.DEEPGRAM_API_KEY
        mod.ELEVENLABS_API_KEY = settings.ELEVENLABS_API_KEY
        mod.LLM_PROVIDER = settings.LLM_PROVIDER
        mod.OLLAMA_BASE_URL = settings.OLLAMA_BASE_URL
        mod.OLLAMA_MODEL = settings.OLLAMA_MODEL
        mod.TTS_PROVIDER = settings.TTS_PROVIDER
        mod._active_llm = settings._active_llm
        mod._active_tts = settings._active_tts
