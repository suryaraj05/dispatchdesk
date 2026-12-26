"""WebSocket /audio endpoint — mic PCM in, STT + LLM + TTS out."""

from __future__ import annotations

import asyncio
import logging
import ssl
import time
from typing import List, Optional

import websockets
from deepgram import AsyncDeepgramClient
from deepgram.core.events import EventType
from fastapi import WebSocket, WebSocketDisconnect

from voxgraph.core import settings
from voxgraph.memory.service import memory_snapshot
from voxgraph.voice.stt import extract_transcript
from voxgraph.voice.utterance import (
    ai_is_responding,
    deepgram_keepalive_loop,
    flush_pending_response,
    is_likely_barge_in,
    schedule_debounced_response,
    stage_pending_utterance,
)
from voxgraph.transport.outbound import WsOutbound


logging.basicConfig(level=logging.INFO)
logging.getLogger("websockets").setLevel(logging.WARNING)


async def audio_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()

    if not settings.DEEPGRAM_API_KEY:
        print("ERROR: DEEPGRAM_API_KEY not set")
        await websocket.close(code=1011, reason="Server configuration error")
        return

    deepgram = AsyncDeepgramClient(api_key=settings.DEEPGRAM_API_KEY)

    headers = {"xi-api-key": settings.ELEVENLABS_API_KEY} if settings.ELEVENLABS_API_KEY else None
    tts_ws = None
    if headers and settings._active_tts == "elevenlabs":
        try:
            tts_ws = await websockets.connect(
                settings.ELEVENLABS_URL,
                additional_headers=headers,
                open_timeout=30,
            )
        except Exception as exc:
            print(f"Failed to open persistent ElevenLabs socket: {exc}")
            tts_ws = None

    async with deepgram.listen.v1.connect(
        model="nova-3",
        language="en",
        encoding="linear16",
        sample_rate=settings.SAMPLE_RATE,
        channels=1,
        interim_results=True,
        endpointing=settings.deepgram_endpointing_ms(),
        punctuate=True,
        smart_format=True,
    ) as connection:
        outbound = WsOutbound(websocket)
        outbound.start()
        connection.client_outbound = outbound
        connection.current_tts_task = None
        connection.tts_ws = tts_ws
        connection.utterance_buffer: List[str] = []
        connection.pending_transcript_parts: List[str] = []
        connection.last_interim_transcript = ""
        connection.respond_debounce_task = None
        connection.last_llm_transcript: Optional[str] = None
        connection.last_audio_at = time.monotonic()
        connection.last_utterance_at = time.monotonic()
        debounce_s = settings.debounce_sec()
        connection.memory_cache = memory_snapshot()
        connection.on(EventType.OPEN, lambda _: print("Deepgram connection opened"))
        connection.on(EventType.CLOSE, lambda evt: print(f"Deepgram event CLOSE: {evt}"))
        connection.on(EventType.ERROR, lambda evt: print(f"Deepgram event ERROR: {evt}"))

        async def on_message(message):
            msg_type = getattr(message, "type", type(message).__name__)
            if msg_type != "Results":
                print(f"Deepgram event: {msg_type}")
                return

            transcript = extract_transcript(message)
            if transcript or message.is_final:
                print(
                    f"STT [{msg_type}] transcript={transcript!r} "
                    f"is_final={message.is_final} speech_final={message.speech_final} "
                    f"from_finalize={getattr(message, 'from_finalize', None)}"
                )

            if not message.is_final:
                if transcript and not ai_is_responding(connection):
                    connection.last_interim_transcript = transcript
                return

            if transcript:
                connection.utterance_buffer.append(transcript)
                if not ai_is_responding(connection):
                    connection.last_interim_transcript = transcript

            end_of_utterance = message.speech_final or getattr(message, "from_finalize", False)
            if not end_of_utterance:
                return

            full_transcript = " ".join(connection.utterance_buffer).strip()
            connection.utterance_buffer.clear()
            if not full_transcript:
                if not settings.demo_mode():
                    print("End of utterance but buffer empty — waiting for more segments")
                return

            if ai_is_responding(connection):
                if not is_likely_barge_in(full_transcript):
                    if not settings.demo_mode():
                        print(f"Ignoring echo during AI reply: {full_transcript!r}")
                    return
                print(f"Barge-in: {full_transcript}", flush=True)

            print(f"Utterance segment: {full_transcript}", flush=True)
            stage_pending_utterance(connection, full_transcript)
            connection.last_utterance_at = time.monotonic()
            await schedule_debounced_response(connection, websocket, outbound, debounce_s)

        connection.on(EventType.MESSAGE, on_message)

        listen_task = asyncio.create_task(connection.start_listening())
        keepalive_stop = asyncio.Event()
        keepalive_task = asyncio.create_task(deepgram_keepalive_loop(connection, keepalive_stop))

        try:
            while True:
                try:
                    audio_bytes = await websocket.receive_bytes()
                except WebSocketDisconnect:
                    print("Client websocket disconnected; finalizing Deepgram stream")
                    break

                connection.last_audio_at = time.monotonic()
                if not settings.demo_mode():
                    print(f"Received audio bytes from client: {len(audio_bytes)} bytes")

                try:
                    await connection.send_media(audio_bytes)
                except (websockets.exceptions.ConnectionClosedError, ssl.SSLEOFError, OSError) as exc:
                    print(f"Deepgram send_media failed: {exc}")
                    break
        except Exception as exc:
            print(f"Unhandled audio_endpoint error: {exc}")
        finally:
            keepalive_stop.set()
            keepalive_task.cancel()
            try:
                await keepalive_task
            except asyncio.CancelledError:
                pass

            try:
                await connection.send_finalize()
                await connection.send_close_stream()
            except Exception as exc:
                print(f"Deepgram finalize failed: {exc}")

            try:
                await asyncio.wait_for(listen_task, timeout=5.0)
            except asyncio.TimeoutError:
                print("Timed out waiting for Deepgram to close; cancelling listener")
                listen_task.cancel()
                try:
                    await listen_task
                except asyncio.CancelledError:
                    pass
            except asyncio.CancelledError:
                pass

            await flush_pending_response(connection, websocket, outbound)

            if connection.current_tts_task and not connection.current_tts_task.done():
                try:
                    await asyncio.wait_for(connection.current_tts_task, timeout=90.0)
                except asyncio.TimeoutError:
                    print("LLM/TTS still running after 90s; cancelling")
                    connection.current_tts_task.cancel()
                except asyncio.CancelledError:
                    pass
            try:
                await outbound.close()
            except Exception:
                pass
            try:
                await websocket.close()
            except Exception:
                pass
            if connection.tts_ws is not None:
                try:
                    await connection.tts_ws.close()
                except Exception:
                    pass
