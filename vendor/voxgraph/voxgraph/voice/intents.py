"""Fast direct replies for common voice intents (before LLM)."""

from __future__ import annotations

import re
from typing import List, Optional

ASSISTANT_NAME = "VoxGraph"


def _user_name_from_facts(facts: List[str]) -> Optional[str]:
    """Extract the user's name from semantic facts, if stored."""
    for fact in facts:
        match = re.search(r"user'?s name is ([^.!?]+)", fact, re.I)
        if match:
            return match.group(1).strip()
    return None


def try_direct_voice_reply(transcript: str, semantic_facts: List[str]) -> Optional[str]:
    """
    Handle high-confidence intents without calling the LLM.

    Fixes small-model confusion between "your name" (assistant) vs "my name" (user).
    """
    text = transcript.strip()
    lower = text.lower()

    if not text:
        return None

    # --- Assistant presence ---
    if re.search(
        r"\b(are you there|you there|can you hear me|why are you not speaking|not speaking)\b",
        lower,
    ):
        return "Yes, I'm here. Check your speaker volume if you can't hear me."

    # --- Assistant identity (YOUR name = VoxGraph, not the user) ---
    if re.search(
        r"\b(what('s| is)|tell me|say)\s+your\s+name\b"
        r"|\bwho are you\b"
        r"|\bwhat do you call yourself\b",
        lower,
    ):
        return f"I'm {ASSISTANT_NAME}, your voice assistant."

    if re.search(r"\byour\s+name\b", lower) and "my name" not in lower:
        return f"I'm {ASSISTANT_NAME}."

    # --- User's name (MY name = from memory) ---
    if re.search(
        r"\bwhat('s| is)\s+my\s+name\b"
        r"|\bdo you (know|remember)\s+my\s+name\b"
        r"|\bremember\s+my\s+name\b"
        r"|\btell me my name\b",
        lower,
    ):
        name = _user_name_from_facts(semantic_facts)
        if name:
            return f"Your name is {name}."
        return "I don't know your name yet. You can tell me by saying my name is, then your name."

    # --- Greeting ---
    if re.match(r"^(hi|hello|hey)\b", lower):
        words = re.sub(r"[.!?]+$", "", lower).split()
        if len(words) <= 3 and not re.search(r"\bhow\b", lower):
            name = _user_name_from_facts(semantic_facts)
            if name:
                return f"Hi {name}. How can I help?"
            return "Hi. How can I help?"

    if re.search(r"\bhow are you\b|\bhow('s| is) it going\b|\bwhat('s| is) up\b", lower):
        name = _user_name_from_facts(semantic_facts)
        if name:
            return f"I'm doing well, {name}. How about you?"
        return "I'm doing well. How about you?"

    return None
