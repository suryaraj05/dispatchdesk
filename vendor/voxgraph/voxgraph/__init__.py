"""
VoxGraph — real-time voice AI server.

Run: ``uvicorn voxgraph:app --host 0.0.0.0 --port 8001``

Package layout::

    voxgraph/
    ├── api/          FastAPI app, /audio WebSocket, /config routes
    ├── core/         Settings, .env, runtime reload
    ├── providers/    LLM (Gemini/Ollama) and TTS (Deepgram/ElevenLabs)
    ├── pipeline/     Response orchestration and streaming
    ├── voice/        STT parsing, debounce, barge-in
    ├── memory/       SQLite episodic + semantic memory
    └── transport/    WebSocket outbound queue and events
"""

from __future__ import annotations

from voxgraph.api.app import create_app
from voxgraph.api.audio import audio_endpoint

app = create_app()
app.websocket("/audio")(audio_endpoint)

# Backward-compatible re-exports (config health checks, scripts)
from voxgraph.core import settings as settings  # noqa: E402

GOOGLE_API_KEY = settings.GOOGLE_API_KEY
DEEPGRAM_API_KEY = settings.DEEPGRAM_API_KEY
ELEVENLABS_API_KEY = settings.ELEVENLABS_API_KEY
LLM_PROVIDER = settings.LLM_PROVIDER
OLLAMA_BASE_URL = settings.OLLAMA_BASE_URL
OLLAMA_MODEL = settings.OLLAMA_MODEL
TTS_PROVIDER = settings.TTS_PROVIDER
_active_llm = settings._active_llm
_active_tts = settings._active_tts
