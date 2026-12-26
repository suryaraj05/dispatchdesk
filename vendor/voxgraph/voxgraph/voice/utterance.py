"""Utterance debouncing, merging, and barge-in handling."""

from __future__ import annotations

import asyncio
import time
from typing import List, Optional

from fastapi import WebSocket

from voxgraph.core import settings
from voxgraph.memory.service import refresh_memory_cache
from voxgraph.pipeline.response import respond_to_utterance
from voxgraph.transport.outbound import WsOutbound


def ai_is_responding(connection) -> bool:
    """True while LLM/TTS pipeline is running."""
    task = getattr(connection, "current_tts_task", None)
    return task is not None and not task.done()


def is_likely_barge_in(transcript: str) -> bool:
    """Heuristic: long enough transcript to be intentional user speech, not speaker echo."""
    words = transcript.split()
    return len(words) >= 3 or len(transcript) >= 12


def stage_pending_utterance(connection, transcript: str) -> None:
    """
    Keep the best single utterance for the current debounce window.

    Avoids stacking echo fragments like "Hello." + "Hello?" + "Hello, WaxCraft."
    """
    transcript = transcript.strip()
    if not transcript:
        return
    parts: List[str] = getattr(connection, "pending_transcript_parts", [])
    if not parts:
        connection.pending_transcript_parts = [transcript]
        return
    prev = parts[-1]
    if transcript == prev:
        return
    if prev in transcript or transcript in prev:
        connection.pending_transcript_parts = [max([prev, transcript], key=len)]
        return
    connection.pending_transcript_parts = [transcript]


def merge_pending_transcript(parts: List[str], interim: str) -> str:
    """Build one clean user question from staged segments + trailing interim."""
    full = max(parts, key=len).strip() if parts else ""
    if not full:
        full = interim.strip()
        return full
    if interim and interim not in full:
        if interim.startswith(full):
            full = interim
        elif full not in interim and len(interim) > len(full):
            full = interim
    return full.strip()


async def cancel_debounce_task(connection) -> None:
    task = getattr(connection, "respond_debounce_task", None)
    if task and not task.done():
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def schedule_debounced_response(
    connection,
    websocket: WebSocket,
    outbound: WsOutbound,
    delay_s: float,
) -> None:
    """Call LLM after `delay_s` seconds with no new utterance segments."""
    await cancel_debounce_task(connection)

    async def debounced():
        prefetch = asyncio.create_task(refresh_memory_cache(connection))
        while True:
            silence = time.monotonic() - getattr(connection, "last_utterance_at", 0.0)
            if silence >= delay_s:
                break
            await asyncio.sleep(0.05)

        try:
            await prefetch
        except Exception:
            pass

        parts = list(getattr(connection, "pending_transcript_parts", []))
        interim = (getattr(connection, "last_interim_transcript", "") or "").strip()
        full = merge_pending_transcript(parts, interim)
        if not full:
            return
        if full == getattr(connection, "last_llm_transcript", None):
            connection.pending_transcript_parts = []
            return

        print(f"Debounced utterance (merged): {full}")
        connection.pending_transcript_parts = []
        connection.last_interim_transcript = ""
        await respond_to_utterance(connection, websocket, outbound, full)

    connection.respond_debounce_task = asyncio.create_task(debounced())


async def deepgram_keepalive_loop(connection, stop: asyncio.Event) -> None:
    """Deepgram closes if no audio/text arrives for ~10s; keep alive during LLM+TTS."""
    while not stop.is_set():
        try:
            await connection.send_keep_alive()
        except Exception:
            break
        try:
            await asyncio.wait_for(stop.wait(), timeout=4.0)
        except asyncio.TimeoutError:
            pass


async def flush_pending_response(
    connection,
    websocket: WebSocket,
    outbound: WsOutbound,
) -> None:
    await cancel_debounce_task(connection)

    parts = list(getattr(connection, "pending_transcript_parts", []))
    interim = (getattr(connection, "last_interim_transcript", "") or "").strip()
    full = merge_pending_transcript(parts, interim)
    connection.pending_transcript_parts = []
    if not full:
        return
    connection.last_interim_transcript = ""
    if full == getattr(connection, "last_llm_transcript", None):
        return

    if connection.current_tts_task and not connection.current_tts_task.done():
        print("Updating LLM with fuller transcript after audio ended")
        connection.current_tts_task.cancel()
        try:
            await connection.current_tts_task
        except asyncio.CancelledError:
            pass

    print(f"Flush after audio ended: {full}")
    if getattr(websocket, "client_state", None) and str(websocket.client_state) != "WebSocketState.CONNECTED":
        print("Client already disconnected — skipping flush response")
        return
    await respond_to_utterance(connection, websocket, outbound, full)
