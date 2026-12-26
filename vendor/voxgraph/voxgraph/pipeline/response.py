"""STT → LLM → TTS response orchestration."""

from __future__ import annotations

import asyncio
import traceback

import websockets
from fastapi import WebSocket

from voxgraph.core import settings
from voxgraph.pipeline.elevenlabs import tts_stream
from voxgraph.pipeline.llm_stream import logging_llm_stream, stream_tokens_to_client
from voxgraph.memory.service import get_memory_context, persist_memory
from voxgraph.providers.tts import TtsPlaybackError, deepgram_tts_from_llm, resolve_tts_provider
from voxgraph.transport.events import notify_client
from voxgraph.transport.outbound import WsOutbound


async def response_pipeline(
    connection,
    websocket: WebSocket,
    outbound: WsOutbound,
    full_transcript: str,
) -> None:
    memory = get_memory_context(connection)
    semantic = memory["semantic_facts"]
    episodic = memory["episodic_summary"]
    chat_history = memory["chat_history"]
    base_gen = logging_llm_stream(full_transcript, semantic, episodic, chat_history)
    token_gen = stream_tokens_to_client(base_gen, outbound)
    full_response: str = ""
    provider = resolve_tts_provider(
        settings.TTS_PROVIDER, settings.ELEVENLABS_API_KEY, settings.DEEPGRAM_API_KEY
    )

    try:
        if provider == "deepgram":
            print(f"Using Deepgram TTS ({settings.DEEPGRAM_TTS_MODEL})", flush=True)
            full_response = await deepgram_tts_from_llm(
                token_gen,
                outbound,
                api_key=settings.DEEPGRAM_API_KEY,
                model=settings.DEEPGRAM_TTS_MODEL,
                sample_rate=settings.TTS_SAMPLE_RATE,
                save_audio=settings.save_audio_enabled(),
                quiet=settings.demo_mode(),
            )
            if full_response.strip():
                await notify_client(outbound, "reply_text", full_response)
        elif provider == "elevenlabs":
            ws = getattr(connection, "tts_ws", None)
            if ws is None or getattr(ws, "closed", False):
                headers = {"xi-api-key": settings.ELEVENLABS_API_KEY}
                try:
                    ws = await websockets.connect(
                        settings.ELEVENLABS_URL,
                        additional_headers=headers,
                        open_timeout=30,
                    )
                    connection.tts_ws = ws
                except Exception as exc:
                    print(f"Failed to (re)open ElevenLabs socket: {exc}")
                    ws = None
                    connection.tts_ws = None
            await notify_client(outbound, "status", "Speaking…")
            full_response, _got_audio = await tts_stream(token_gen, outbound, ws)
            if full_response.strip():
                await notify_client(outbound, "reply_text", full_response)
        else:
            parts: list[str] = []
            async for token in token_gen:
                parts.append(token)
            full_response = "".join(parts)
            if full_response.strip():
                print(f"LLM (no TTS): {full_response}", flush=True)
                await notify_client(outbound, "reply_text", full_response)
    except TtsPlaybackError as exc:
        full_response = exc.llm_text.strip()
        print(f"TTS failed, LLM text kept: {full_response[:120]!r}", flush=True)
        await notify_client(
            outbound,
            "error",
            "Voice reply failed (Deepgram disconnected). Text answer below.",
        )
        if full_response:
            await notify_client(outbound, "reply_text", full_response)
    except Exception as exc:
        print(f"Response pipeline error: {exc}", flush=True)
        await notify_client(outbound, "error", f"Reply failed: {exc}")
        traceback.print_exc()
        return

    if full_response.strip():
        print(f"LLM reply: {full_response}", flush=True)
        asyncio.create_task(persist_memory(full_transcript, full_response, connection))
    await notify_client(outbound, "status", "Ready — speak anytime")
    print("Response pipeline finished", flush=True)


async def respond_to_utterance(
    connection,
    websocket: WebSocket,
    outbound: WsOutbound,
    full_transcript: str,
) -> None:
    print(f"Sending to LLM: {full_transcript}", flush=True)
    if settings.stt_only_mode():
        print("(STT_ONLY set — skipping LLM/TTS)")
        await notify_client(outbound, "user_transcript", full_transcript)
        return

    await notify_client(outbound, "user_transcript", full_transcript)
    await notify_client(outbound, "status", "Thinking…")

    if connection.current_tts_task and not connection.current_tts_task.done():
        print("Cancelling previous response (new question)")
        connection.current_tts_task.cancel()
        try:
            await connection.current_tts_task
        except asyncio.CancelledError:
            pass

    async def run_pipeline():
        try:
            await response_pipeline(connection, websocket, outbound, full_transcript)
        except asyncio.CancelledError:
            print("Response pipeline cancelled")
            raise
        except Exception as exc:
            print(f"LLM/TTS pipeline failed: {exc}")
            traceback.print_exc()
            await notify_client(outbound, "error", f"Pipeline failed: {exc}")

    connection.last_llm_transcript = full_transcript
    connection.current_tts_task = asyncio.create_task(run_pipeline())
