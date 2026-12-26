"""Episodic and semantic memory for voice sessions."""

from __future__ import annotations

import asyncio
from typing import List

from voxgraph.memory.store import MemoryStore, extract_facts_from_transcript
from voxgraph.core.settings import (
    DEFAULT_USER_ID,
    voice_episodic_chars,
    voice_episodic_turns,
)

memory_store = MemoryStore()


def memory_snapshot() -> dict:
    turn_limit = voice_episodic_turns()
    char_limit = voice_episodic_chars()
    semantic_facts = memory_store.get_facts(DEFAULT_USER_ID)
    episodic_summary = memory_store.format_episodic_context(
        DEFAULT_USER_ID,
        max_turns=turn_limit,
        max_chars=char_limit,
    )
    chat_history = memory_store.get_chat_messages(
        DEFAULT_USER_ID,
        max_turns=turn_limit,
        max_chars=char_limit,
    )
    turn_count = sum(1 for m in chat_history if m.get("role") == "user")
    if turn_count:
        print(
            f"[memory] loaded {turn_count} prior turns ({len(episodic_summary)} chars context)",
            flush=True,
        )
    return {
        "semantic_facts": semantic_facts,
        "episodic_summary": episodic_summary,
        "chat_history": chat_history,
    }


async def refresh_memory_cache(connection) -> None:
    connection.memory_cache = await asyncio.to_thread(memory_snapshot)


def get_memory_context(connection) -> dict:
    cached = getattr(connection, "memory_cache", None)
    if cached:
        return cached
    ctx = memory_snapshot()
    connection.memory_cache = ctx
    return ctx


async def update_memory(transcript: str, llm_response: str) -> None:
    """Persist semantic facts and append episodic turn."""
    user_id = DEFAULT_USER_ID
    extracted = extract_facts_from_transcript(transcript)
    for fact_key, fact in extracted:
        memory_store.upsert_fact(user_id, fact_key, fact)
        print(f"[memory] semantic ({fact_key}): {fact}", flush=True)

    memory_store.add_turn(user_id, transcript, llm_response)
    print(f"[memory] episodic turn saved ({len(transcript)} chars in)", flush=True)


async def persist_memory(full_transcript: str, full_response: str, connection) -> None:
    try:
        await update_memory(full_transcript, full_response)
        await refresh_memory_cache(connection)
    except Exception as exc:
        print(f"[memory] update failed: {exc}", flush=True)
