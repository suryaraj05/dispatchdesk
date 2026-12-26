"""ElevenLabs WebSocket TTS streaming."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import List, Optional
import wave

import websockets
from fastapi import WebSocket, WebSocketDisconnect

from voxgraph.core import settings
from voxgraph.core.paths import PROJECT_ROOT
from voxgraph.pipeline.llm_stream import text_to_async_iter
from voxgraph.providers.tts import deepgram_tts_from_llm
from voxgraph.transport.outbound import WsOutbound


def parse_elevenlabs_event(message) -> tuple[Optional[bytes], bool]:
    """Parse ElevenLabs JSON message and return (audio, is_final)."""
    if isinstance(message, (bytes, bytearray, memoryview)):
        raw = bytes(message) if isinstance(message, memoryview) else message
        try:
            message = raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw, False
    if not isinstance(message, str):
        return None, False
    try:
        data = json.loads(message)
    except json.JSONDecodeError:
        return None, False
    audio = None
    audio_b64 = data.get("audio")
    if audio_b64:
        audio = base64.b64decode(audio_b64)
    is_final = bool(data.get("isFinal") or data.get("is_final") or data.get("final"))
    return audio, is_final


def save_tts_wav(path: Path, pcm_s16le: bytes, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_s16le)


async def tts_stream(token_stream, client_send: WebSocket | WsOutbound, tts_ws=None) -> tuple[str, bool]:
    if not settings.ELEVENLABS_API_KEY:
        print("ELEVENLABS_API_KEY not set — skipping TTS, LLM text only")
        llm_text_parts_no_key: list[str] = []
        async for token in token_stream:
            llm_text_parts_no_key.append(token)
        return "".join(llm_text_parts_no_key), False

    headers = {"xi-api-key": settings.ELEVENLABS_API_KEY}
    save_audio = settings.save_audio_enabled()
    tts_chunks: Optional[List[bytes]] = [] if save_audio else None
    quiet = settings.demo_mode()
    token_q: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=512)
    llm_text_parts: list[str] = []
    saw_audio = False
    full_llm_text = ""

    async def llm_to_queue() -> None:
        try:
            async for token in token_stream:
                llm_text_parts.append(token)
                await token_q.put(token)
        finally:
            await token_q.put(None)

    llm_task = asyncio.create_task(llm_to_queue())

    own_ws = False
    ws = tts_ws
    if ws is None:
        ws = await websockets.connect(
            settings.ELEVENLABS_URL,
            additional_headers=headers,
            open_timeout=30,
        )
        own_ws = True
    try:
        await ws.send(json.dumps({
            "text": " ",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
        }))

        async def sender():
            while True:
                token = await token_q.get()
                if token is None:
                    break
                if not quiet:
                    try:
                        print(f"Sending token to TTS: {token}")
                    except Exception:
                        print("Sending token to TTS: <unprintable>")
                await ws.send(json.dumps({"text": token}))
            await ws.send(json.dumps({"text": ""}))

        sender_task = asyncio.create_task(sender())
        while True:
            try:
                message = await asyncio.wait_for(
                    ws.recv(),
                    timeout=8.0 if saw_audio else 20.0,
                )
            except asyncio.TimeoutError:
                if sender_task.done():
                    break
                continue
            except websockets.exceptions.ConnectionClosed as exc:
                print(f"ElevenLabs stream closed: {exc}")
                break

            audio, is_final = parse_elevenlabs_event(message)
            if audio:
                saw_audio = True
                if tts_chunks is not None:
                    tts_chunks.append(audio)
                if not quiet:
                    print(f"TTS audio chunk (live): {len(audio)} bytes")
                try:
                    await client_send.send_bytes(audio)
                    if not quiet and tts_chunks is not None and len(tts_chunks) == 1:
                        print("First TTS chunk sent to client", flush=True)
                except (
                    websockets.exceptions.ConnectionClosedError,
                    ConnectionResetError,
                    WebSocketDisconnect,
                    RuntimeError,
                ) as exc:
                    print(f"Client closed during live TTS stream: {exc}")
                    break
            if is_final and sender_task.done():
                break

        await sender_task
        await llm_task
        full_llm_text = "".join(llm_text_parts)
    finally:
        if own_ws:
            try:
                await ws.close()
            except Exception:
                pass

    if not saw_audio and full_llm_text.strip() and settings.DEEPGRAM_API_KEY:
        print("ElevenLabs produced no audio — falling back to Deepgram TTS", flush=True)
        await deepgram_tts_from_llm(
            text_to_async_iter(full_llm_text),
            client_send,
            api_key=settings.DEEPGRAM_API_KEY,
            model=settings.DEEPGRAM_TTS_MODEL,
            sample_rate=settings.TTS_SAMPLE_RATE,
            save_audio=settings.save_audio_enabled(),
            quiet=settings.demo_mode(),
        )
        return full_llm_text, True

    if tts_chunks is None:
        return full_llm_text, saw_audio

    if not tts_chunks:
        print("WARNING: ElevenLabs returned no audio")
        return full_llm_text, False

    combined = b"".join(tts_chunks)
    out_dir = PROJECT_ROOT
    if settings.ELEVENLABS_OUTPUT_FORMAT.startswith("pcm"):
        out_path = out_dir / "last_response.wav"
        save_tts_wav(out_path, combined, settings.TTS_SAMPLE_RATE)
    else:
        out_path = out_dir / "last_response.mp3"
        out_path.write_bytes(combined)
    print(f"Saved TTS -> {out_path} ({len(combined)} bytes)")
    print(f"Play with: start {out_path}")

    return full_llm_text, True
