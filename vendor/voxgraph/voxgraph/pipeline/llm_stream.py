"""LLM token streaming and WebSocket reply mirroring."""

from __future__ import annotations

from typing import List

from voxgraph.providers.llm import llm_token_stream
from voxgraph.voice.intents import try_direct_voice_reply
from voxgraph.transport.events import notify_client
from voxgraph.transport.outbound import WsOutbound
from voxgraph.core import settings


async def llm_stream(
    transcript: str,
    semantic_facts: List[str],
    episodic_summary: str,
    chat_history: List[dict],
):
    direct = try_direct_voice_reply(transcript, semantic_facts)
    if direct:
        print(f"[intent] direct reply: {direct}", flush=True)
        yield direct
        return

    async for token in llm_token_stream(
        transcript,
        semantic_facts,
        episodic_summary,
        chat_history=chat_history,
        demo_mode=settings.demo_mode(),
        provider=settings._active_llm,
        google_api_key=settings.GOOGLE_API_KEY,
        gemini_model=settings.GEMINI_MODEL,
        gemini_fallbacks=settings.GEMINI_MODEL_FALLBACKS,
        ollama_base_url=settings.OLLAMA_BASE_URL,
        ollama_model=settings.OLLAMA_MODEL,
    ):
        yield token


async def logging_llm_stream(
    transcript: str,
    semantic_facts: List[str],
    episodic_summary: str,
    chat_history: List[dict],
):
    """Wrapper around `llm_stream` that logs each token as it is produced."""
    quiet = settings.demo_mode()
    async for token in llm_stream(transcript, semantic_facts, episodic_summary, chat_history):
        if not quiet:
            try:
                print(f"LLM token: {token}")
            except Exception:
                print("LLM token: <unprintable>")
        yield token
    if not quiet:
        print("LLM stream completed")


async def stream_tokens_to_client(token_gen, outbound: WsOutbound):
    """Mirror LLM tokens to the WebSocket client as reply_start / reply_delta / reply_done."""
    started = False
    async for token in token_gen:
        if not started:
            await notify_client(outbound, "reply_start", "")
            started = True
        await notify_client(outbound, "reply_delta", token)
        yield token
    if started:
        await notify_client(outbound, "reply_done", "")


async def text_to_async_iter(text: str):
    """Yield a single string as a one-item async iterator (for TTS replay)."""
    yield text
