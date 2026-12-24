"""Wires the real VoxGraph `/audio` pipeline (Deepgram STT -> brain -> TTS) to the DispatchDesk orchestrator.

VoxGraph exposes no brain hook and its `audio_endpoint` knows nothing about caller identity, so this
module does the minimum, all in one place and reversible with `uninstall()`:

  * `audio_gateway` is a WebSocket route that reads `?phone=`, starts a session (Mnemo recall + caller-ID
    verification), stores it in a ContextVar, then delegates to VoxGraph's own `audio_endpoint`. Every task
    VoxGraph spawns inherits that context, which is how the seams below find the call they belong to.
  * seam 1: `voxgraph.pipeline.llm_stream.llm_stream` -> our orchestrator (VoxGraph keeps doing STT,
    debounce, barge-in, TTS streaming and the client protocol).
  * seam 2: VoxGraph's own single-user memory (`persist_memory` / `get_memory_context`) is neutralised;
    Mnemo is the only memory, keyed per caller.
  * seam 3: `WsOutbound.send_bytes` records time-to-first-audio for the turn.
  * seam 4: `voxgraph.api.audio.extract_transcript` records per-utterance STT lag (last speech frame to final transcript).
  * seam 5: the Deepgram SDK opens its STT socket with `websockets.legacy`, which ignores HTTP(S)_PROXY, so on a
    proxied network (campus / corporate) it times out while REST calls still work. We swap in the modern
    `websockets` client, which honours the proxy environment variables.

stt_ms / tts_ttfa_ms only exist on this live audio path (they are NULL for text-driven turns).
"""
from __future__ import annotations

import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

# RMS of int16 samples. Silence from the mic client sits well under this; speech does not.
_SPEECH_RMS = 400.0

from fastapi import WebSocket

from core.llm import ensure_voxgraph_importable
from core.observability import span
from core.orchestrator import CallSession, DispatchOrchestrator


@dataclass
class GatewayState:
    orchestrator: DispatchOrchestrator
    session: CallSession
    t0_audio: float | None = None  # perf_counter when the first mic frame arrived
    last_speech_at: float | None = None  # perf_counter of the newest frame that contained speech
    stt_ms: float | None = None  # recognition lag of the latest final transcript
    pending_tts: tuple[int, float] | None = None  # (telemetry row id, perf_counter when text reached TTS)
    stt_samples: list[float] = field(default_factory=list)

    def note_audio(self, pcm: bytes) -> None:
        now = time.perf_counter()
        if self.t0_audio is None:
            self.t0_audio = now
        if _pcm_is_speech(pcm):
            self.last_speech_at = now

    def note_final_transcript(
        self, start_s: float = 0.0, duration_s: float = 0.0, arrival: float | None = None, *, text: str | None = None,
    ) -> float | None:
        """Lag from the last speech frame of this utterance to the final transcript.

        Deepgram's own start/duration stay near zero across a long call, so timing against the
        first mic frame turns into the call duration (the 14s / 21s / 31s pills). Empty finals
        are ignored, and the speech mark is cleared so the next utterance cannot inherit it.
        `start_s` / `duration_s` are accepted and unused; callers still pass Deepgram's fields."""
        del start_s, duration_s
        if text is not None and not text.strip():
            return None
        if self.last_speech_at is None:
            return None
        arrival = time.perf_counter() if arrival is None else arrival
        lag_ms = (arrival - self.last_speech_at) * 1000.0
        self.last_speech_at = None
        if lag_ms < 0:
            return None
        self.stt_ms = lag_ms
        self.stt_samples.append(lag_ms)
        return lag_ms

    def take_stt_ms(self) -> float | None:
        v, self.stt_ms = self.stt_ms, None
        return v


_current: ContextVar[GatewayState | None] = ContextVar("dispatchdesk_gateway", default=None)
_originals: dict[str, Any] = {}


def current_gateway() -> GatewayState | None:
    return _current.get()


def _pcm_is_speech(pcm: bytes) -> bool:
    """True when a linear16 frame is louder than room silence. Samples are read sparsely."""
    n = len(pcm) // 2
    if n < 8:
        return False
    acc = 0
    count = 0
    for i in range(0, n, 8):
        sample = int.from_bytes(pcm[i * 2:i * 2 + 2], "little", signed=True)
        acc += sample * sample
        count += 1
    return (acc / count) ** 0.5 >= _SPEECH_RMS


def _speakable_chunks(text: str):
    words = text.split(" ")
    for i, w in enumerate(words):
        yield w + (" " if i < len(words) - 1 else "")


async def _dispatch_llm_stream(transcript: str, semantic_facts, episodic_summary, chat_history):
    gs = _current.get()
    if gs is None:  # not a DispatchDesk call: behave like stock VoxGraph
        async for tok in _originals["llm_stream"](transcript, semantic_facts, episodic_summary, chat_history):
            yield tok
        return
    result = await gs.orchestrator.handle_turn(gs.session, transcript, stt_ms=gs.take_stt_ms())
    if result.turn.id is not None:
        # Armed here, stamped by the first PCM frame in `_timed_send_bytes`. A barge-in that
        # cancels this task before that frame leaves the pill empty: there was no audio to time.
        # The 5-turn call's missing Turn 2 span was that case (playback cancelled during Gemini).
        gs.pending_tts = (result.turn.id, time.perf_counter())
    for chunk in _speakable_chunks(result.reply):
        yield chunk


async def _noop_persist(*_a, **_k) -> None:
    return None


def _empty_memory(_connection) -> dict:
    return {"semantic_facts": [], "episodic_summary": "", "chat_history": []}


async def _timed_send_bytes(self, pcm: bytes) -> None:
    gs = _current.get()
    if gs is not None and gs.pending_tts is not None and pcm:
        turn_id, t_ready = gs.pending_tts
        gs.pending_tts = None
        ms = (time.perf_counter() - t_ready) * 1000.0
        orch = gs.orchestrator
        orch.telemetry.update_turn(turn_id, tts_ttfa_ms=ms)
        orch.bus.publish("turn.updated", {"id": turn_id, "tts_ttfa_ms": ms}, session_id=gs.session.session_id)
        with span("tts_synthesize", tts_ttfa_ms=ms):
            pass
    await _originals["send_bytes"](self, pcm)


def _use_proxy_aware_deepgram_socket() -> None:
    """Make the Deepgram SDK's async STT socket go through websockets.asyncio (proxy-aware) instead of legacy."""
    try:
        from deepgram.listen.v1 import client as dg_client  # noqa: PLC0415
        from websockets.asyncio.client import connect as modern_connect  # noqa: PLC0415
    except ImportError:  # older SDK / websockets: leave the stock behaviour
        return

    _originals["dg_connect"] = dg_client.websockets_client_connect

    def connect(url, *, extra_headers=None, **kwargs):
        return modern_connect(url, additional_headers=extra_headers, **kwargs)

    dg_client.websockets_client_connect = connect


def install() -> None:
    """Idempotently patch the VoxGraph seams."""
    if _originals:
        return
    ensure_voxgraph_importable()
    from voxgraph.api import audio as vox_audio  # noqa: PLC0415
    from voxgraph.pipeline import llm_stream as vox_llm_stream  # noqa: PLC0415
    from voxgraph.pipeline import response as vox_response  # noqa: PLC0415
    from voxgraph.transport.outbound import WsOutbound  # noqa: PLC0415

    _originals.update(
        llm_stream=vox_llm_stream.llm_stream,
        persist_memory=vox_response.persist_memory,
        get_memory_context=vox_response.get_memory_context,
        send_bytes=WsOutbound.send_bytes,
        extract_transcript=vox_audio.extract_transcript,
    )
    _use_proxy_aware_deepgram_socket()
    vox_llm_stream.llm_stream = _dispatch_llm_stream
    vox_response.persist_memory = _noop_persist
    vox_response.get_memory_context = _empty_memory
    WsOutbound.send_bytes = _timed_send_bytes

    original_extract = vox_audio.extract_transcript

    def timed_extract(message):
        text = original_extract(message)
        gs = _current.get()
        if gs is not None and getattr(message, "is_final", False):
            gs.note_final_transcript(text=text or "")
        return text

    vox_audio.extract_transcript = timed_extract


def uninstall() -> None:
    if not _originals:
        return
    from voxgraph.api import audio as vox_audio  # noqa: PLC0415
    from voxgraph.pipeline import llm_stream as vox_llm_stream  # noqa: PLC0415
    from voxgraph.pipeline import response as vox_response  # noqa: PLC0415
    from voxgraph.transport.outbound import WsOutbound  # noqa: PLC0415

    vox_llm_stream.llm_stream = _originals["llm_stream"]
    vox_response.persist_memory = _originals["persist_memory"]
    vox_response.get_memory_context = _originals["get_memory_context"]
    WsOutbound.send_bytes = _originals["send_bytes"]
    if "dg_connect" in _originals:
        from deepgram.listen.v1 import client as dg_client  # noqa: PLC0415

        dg_client.websockets_client_connect = _originals["dg_connect"]
    vox_audio.extract_transcript = _originals["extract_transcript"]
    _originals.clear()


async def audio_gateway(websocket: WebSocket) -> None:
    """`WS /audio?phone=+91...` — VoxGraph's audio loop, bound to a DispatchDesk call session."""
    from voxgraph.api.audio import audio_endpoint  # noqa: PLC0415

    orchestrator: DispatchOrchestrator = websocket.app.state.orchestrator
    phone = websocket.query_params.get("phone") or getattr(websocket.app.state, "voice_phone", None)
    session = await orchestrator.start_session(phone)
    gs = GatewayState(orchestrator, session)
    token = _current.set(gs)

    original_receive = websocket.receive_bytes

    async def receive_bytes() -> bytes:
        data = await original_receive()
        gs.note_audio(data)
        return data

    websocket.receive_bytes = receive_bytes  # type: ignore[method-assign]
    try:
        await audio_endpoint(websocket)  # returns after VoxGraph has flushed the last reply
    finally:
        _current.reset(token)
        await orchestrator.close_session(session)
