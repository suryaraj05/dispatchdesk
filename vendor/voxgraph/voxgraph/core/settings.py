"""Environment loading and runtime configuration for VoxGraph."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google.genai import client as genai_client

from voxgraph.core.paths import PROJECT_ROOT
from voxgraph.providers.llm import resolve_llm_provider
from voxgraph.providers.tts import resolve_tts_provider

ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE, override=True)

DEFAULT_USER_ID = "default"
SAMPLE_RATE = 16000
VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"  # ElevenLabs Adam voice
GEMINI_MODEL_FALLBACKS = ("gemini-2.5-flash", "gemini-flash-latest")

# Mutable runtime settings (updated via /config/apply)
GOOGLE_API_KEY: Optional[str] = os.getenv("GOOGLE_API_KEY")
DEEPGRAM_API_KEY: Optional[str] = os.getenv("DEEPGRAM_API_KEY")
ELEVENLABS_API_KEY: Optional[str] = os.getenv("ELEVENLABS_API_KEY")
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TTS_PROVIDER: str = os.getenv("TTS_PROVIDER", "auto")
DEEPGRAM_TTS_MODEL: str = os.getenv("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en")
ELEVENLABS_OUTPUT_FORMAT: str = os.getenv("ELEVENLABS_OUTPUT_FORMAT", "pcm_24000")
TTS_SAMPLE_RATE: int = int(os.getenv("TTS_SAMPLE_RATE", "24000"))

_active_llm: str = resolve_llm_provider(LLM_PROVIDER)
_active_tts: str = resolve_tts_provider(TTS_PROVIDER, ELEVENLABS_API_KEY, DEEPGRAM_API_KEY)
_genai = None

ELEVENLABS_URL = (
    f"wss://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}/stream-input"
    f"?model_id=eleven_multilingual_v2&output_format={ELEVENLABS_OUTPUT_FORMAT}"
)

STATIC_DIR = PROJECT_ROOT / "static"


def stt_only_mode() -> bool:
    return os.getenv("STT_ONLY", "").strip().lower() in ("1", "true", "yes")


def demo_mode() -> bool:
    return os.getenv("DEMO_MODE", "").strip().lower() in ("1", "true", "yes")


def debounce_sec() -> float:
    raw = os.getenv("UTTERANCE_DEBOUNCE_SEC", "").strip()
    if raw:
        return float(raw)
    return 0.12 if demo_mode() else 2.5


def deepgram_endpointing_ms() -> int:
    raw = os.getenv("DEEPGRAM_ENDPOINTING_MS", "").strip()
    if raw:
        return int(raw)
    return 180 if demo_mode() else 300


def voice_episodic_turns() -> int:
    raw = os.getenv("VOICE_EPISODIC_TURNS", "").strip()
    if raw:
        return max(2, int(raw))
    return int(os.getenv("EPISODIC_MAX_TURNS", "30"))


def voice_episodic_chars() -> int:
    raw = os.getenv("VOICE_EPISODIC_CHARS", "").strip()
    if raw:
        return max(500, int(raw))
    return int(os.getenv("EPISODIC_MAX_CHARS", "12000"))


def save_audio_enabled() -> bool:
    return os.getenv("SAVE_AUDIO", "1").strip().lower() not in ("0", "false", "no")


def allowed_origins() -> list[str]:
    defaults = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ]
    extra = os.getenv("ALLOWED_ORIGINS", "").strip()
    if extra:
        return [origin.strip() for origin in extra.split(",") if origin.strip()]
    return defaults


def get_genai():
    global _genai
    if _genai is None:
        if not GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY is not set")
        _genai = genai_client.Client(api_key=GOOGLE_API_KEY)
    return _genai


def reload() -> None:
    """Refresh module globals after /config/apply updates os.environ."""
    global GOOGLE_API_KEY, DEEPGRAM_API_KEY, ELEVENLABS_API_KEY
    global LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL, TTS_PROVIDER
    global _active_llm, _active_tts, _genai, ELEVENLABS_URL

    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
    ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    TTS_PROVIDER = os.getenv("TTS_PROVIDER", "auto")
    _active_llm = resolve_llm_provider(LLM_PROVIDER)
    _active_tts = resolve_tts_provider(TTS_PROVIDER, ELEVENLABS_API_KEY, DEEPGRAM_API_KEY)
    _genai = None
    ELEVENLABS_URL = (
        f"wss://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}/stream-input"
        f"?model_id=eleven_multilingual_v2&output_format={ELEVENLABS_OUTPUT_FORMAT}"
    )


def log_startup() -> None:
    print(
        f"[env] {ENV_FILE} | LLM={_active_llm}"
        + (f" ({OLLAMA_MODEL})" if _active_llm == "ollama" else f" ({GEMINI_MODEL})")
        + f" | TTS={_active_tts} | Deepgram={'set' if DEEPGRAM_API_KEY else 'missing'}"
        + f" | STT_ONLY={os.getenv('STT_ONLY', '')!r}",
        flush=True,
    )


log_startup()
