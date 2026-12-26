"""TTS providers for VoxGraph (ElevenLabs + Deepgram Aura fallback)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from pathlib import Path
from typing import AsyncIterator, List, Optional, Union

import httpx
import websockets
from fastapi import WebSocket, WebSocketDisconnect

from voxgraph.core.paths import PROJECT_ROOT
from voxgraph.transport.outbound import WsOutbound
from voxgraph.transport.events import notify_client

ClientSendTarget = Union[WebSocket, WsOutbound]

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
CLAUSE_SPLIT = re.compile(r"(?<=[,;:])\s+")

_shared_http: httpx.AsyncClient | None = None


class TtsPlaybackError(Exception):
    """Deepgram TTS failed after the LLM already produced text."""

    def __init__(self, llm_text: str, cause: Exception):
        super().__init__(str(cause))
        self.llm_text = llm_text
        self.cause = cause


def _reset_http_client() -> None:
    global _shared_http
    _shared_http = None


def _get_http_client() -> httpx.AsyncClient:
    """Reuse one HTTP client for Deepgram TTS (avoids connection setup per phrase)."""
    global _shared_http
    if _shared_http is None:
        _shared_http = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=4.0),
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
    return _shared_http


def _tts_min_phrase_chars() -> int:
    raw = os.getenv("TTS_MIN_PHRASE_CHARS", "").strip()
    if raw:
        return max(8, int(raw))
    return 12


def resolve_tts_provider(explicit: str, elevenlabs_key: Optional[str], deepgram_key: Optional[str]) -> str:
    """
    Resolve which TTS backend to use.

    @param explicit - TTS_PROVIDER env value (auto | elevenlabs | deepgram | none)
    @returns one of: elevenlabs, deepgram, none
    """
    choice = (explicit or "auto").strip().lower()
    if choice == "none":
        return "none"
    if choice == "elevenlabs":
        return "elevenlabs" if elevenlabs_key else ("deepgram" if deepgram_key else "none")
    if choice == "deepgram":
        return "deepgram" if deepgram_key else "none"
    if elevenlabs_key:
        return "elevenlabs"
    if deepgram_key:
        return "deepgram"
    return "none"


def _pop_ready_phrases(buffer: str, *, min_chars: int, final: bool) -> tuple[list[str], str]:
    """
    Extract speakable phrase chunks for TTS.

    Prefer full sentences/clauses so Deepgram gets natural phrases (not word-by-word).
    """
    phrases: list[str] = []
    buf = buffer

    while buf:
        split_done = False

        match = re.search(r"[.!?]+\s*", buf)
        if match and match.end() > 0:
            chunk = buf[: match.end()].strip()
            buf = buf[match.end() :]
            if chunk:
                phrases.append(chunk)
            split_done = True
            continue

        match = re.search(r"[,;:]\s*", buf)
        if match and match.end() >= min_chars:
            chunk = buf[: match.end()].strip()
            buf = buf[match.end() :]
            if chunk:
                phrases.append(chunk)
            split_done = True
            continue

        if len(buf) >= min_chars * 3:
            cut = buf.rfind(" ", min_chars, len(buf) - 4)
            if cut > 0:
                chunk = buf[:cut].strip()
                buf = buf[cut + 1 :]
                if chunk:
                    phrases.append(chunk)
                split_done = True
                continue

        if not split_done:
            break

    if final:
        tail = buf.strip()
        if tail:
            phrases.append(tail)
        buf = ""

    return phrases, buf


async def _send_pcm_to_client(target: ClientSendTarget, pcm: bytes, quiet: bool) -> None:
    """Forward PCM bytes to the browser/client WebSocket."""
    try:
        if isinstance(target, WsOutbound):
            await target.send_bytes(pcm)
        else:
            await target.send_bytes(pcm)
    except (
        websockets.exceptions.ConnectionClosedError,
        ConnectionResetError,
        WebSocketDisconnect,
        RuntimeError,
    ) as exc:
        if not quiet:
            print(f"Client closed during TTS playback: {exc}")
        raise


async def deepgram_speak_pcm(
    text: str,
    *,
    api_key: str,
    model: str,
    sample_rate: int,
    websocket: ClientSendTarget,
    tts_chunks: Optional[List[bytes]],
    quiet: bool,
    http_client: Optional[httpx.AsyncClient] = None,
) -> None:
    """
    Synthesize one text chunk with Deepgram Aura REST API (linear16 PCM).

    @param text - Sentence or phrase to speak
    @param api_key - Deepgram API key (same as STT)
    """
    text = text.strip()
    if not text:
        return

    url = (
        "https://api.deepgram.com/v1/speak"
        f"?model={model}&encoding=linear16&container=none&sample_rate={sample_rate}"
    )
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "application/json",
    }
    retry_errors = (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError, httpx.WriteError)

    for attempt in range(3):
        client = _get_http_client()
        bytes_sent = 0
        try:
            async with client.stream("POST", url, headers=headers, json={"text": text}) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise RuntimeError(
                        f"Deepgram TTS failed ({response.status_code}): "
                        f"{body.decode(errors='replace')[:200]}"
                    )
                async for chunk in response.aiter_bytes():
                    if not chunk:
                        continue
                    if tts_chunks is not None:
                        tts_chunks.append(chunk)
                    bytes_sent += len(chunk)
                    if not quiet:
                        print(f"Deepgram TTS chunk: {len(chunk)} bytes")
                    await _send_pcm_to_client(websocket, chunk, quiet)
            print(f"[tts] sent {bytes_sent} bytes to client: {text[:60]!r}", flush=True)
            if bytes_sent == 0:
                raise RuntimeError("Deepgram returned no audio data")
            return
        except retry_errors as exc:
            _reset_http_client()
            if attempt >= 2:
                raise RuntimeError(f"Deepgram TTS connection lost: {exc}") from exc
            print(f"Deepgram TTS retry {attempt + 1}/3 after: {exc}", flush=True)
            await asyncio.sleep(0.3 * (attempt + 1))


async def deepgram_tts_from_llm(
    token_stream: AsyncIterator[str],
    websocket: ClientSendTarget,
    *,
    api_key: str,
    model: str,
    sample_rate: int,
    save_audio: bool,
    quiet: bool,
) -> str:
    """
    Stream Gemini tokens to speech via Deepgram — phrase chunks, pipelined HTTP.

    @returns Full LLM text
    """
    tts_chunks: Optional[List[bytes]] = [] if save_audio else None
    llm_parts: list[str] = []
    phrase_buf = ""
    min_chars = _tts_min_phrase_chars()
    http_client = _get_http_client()
    speak_q: asyncio.Queue[Optional[str]] = asyncio.Queue()
    speaking_announced = False

    async def announce_speaking() -> None:
        nonlocal speaking_announced
        if speaking_announced:
            return
        speaking_announced = True
        await notify_client(websocket, "status", "Speaking…")

    async def speak_worker() -> None:
        while True:
            phrase = await speak_q.get()
            if phrase is None:
                break
            await announce_speaking()
            await deepgram_speak_pcm(
                phrase,
                api_key=api_key,
                model=model,
                sample_rate=sample_rate,
                websocket=websocket,
                tts_chunks=tts_chunks,
                quiet=quiet,
                http_client=http_client,
            )

    worker = asyncio.create_task(speak_worker())

    async def enqueue_phrases(*, final: bool = False) -> None:
        nonlocal phrase_buf
        ready, phrase_buf = _pop_ready_phrases(phrase_buf, min_chars=min_chars, final=final)
        for phrase in ready:
            await speak_q.put(phrase)

    async for token in token_stream:
        llm_parts.append(token)
        phrase_buf += token
        await enqueue_phrases()

    await enqueue_phrases(final=True)
    await speak_q.put(None)
    try:
        await worker
    except Exception as exc:
        raise TtsPlaybackError("".join(llm_parts), exc) from exc

    if tts_chunks is not None and tts_chunks:
        combined = b"".join(tts_chunks)
        out_path = PROJECT_ROOT / "last_response.wav"
        import wave

        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(combined)
        print(f"Saved TTS -> {out_path} ({len(combined)} bytes)")

    return "".join(llm_parts)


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
