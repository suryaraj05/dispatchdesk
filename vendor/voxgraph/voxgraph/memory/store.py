"""Persistent memory: semantic facts + episodic conversation turns."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from voxgraph.core.paths import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "voxgraph.db"


class MemoryStore:
    """SQLite-backed semantic facts and rolling episodic turns."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS semantic_facts (
                user_id TEXT NOT NULL,
                fact_key TEXT NOT NULL DEFAULT 'general',
                fact TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT '',
                UNIQUE(user_id, fact_key)
            );

            CREATE TABLE IF NOT EXISTS episodic_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                user_text TEXT NOT NULL,
                ai_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_episodic_turns_user
                ON episodic_turns(user_id, id DESC);

            CREATE TABLE IF NOT EXISTS episodic_memory (
                user_id TEXT PRIMARY KEY,
                summary TEXT NOT NULL DEFAULT ''
            );
            """
        )
        self._migrate_legacy_facts()
        self._backfill_semantic_from_legacy("default")
        self.conn.commit()

    def _backfill_semantic_from_legacy(self, user_id: str) -> None:
        """Extract semantic facts once from the old episodic summary blob."""
        legacy = self.get_episodic_summary_legacy(user_id)
        if not legacy:
            return
        for fact_key, fact in extract_facts_from_transcript(legacy):
            self.upsert_fact(user_id, fact_key, fact)

    def _migrate_legacy_facts(self) -> None:
        """Move old semantic_facts rows (no fact_key column) into keyed rows."""
        cols = [row[1] for row in self.conn.execute("PRAGMA table_info(semantic_facts)")]
        if "fact_key" in cols:
            return
        rows = self.conn.execute("SELECT user_id, fact FROM semantic_facts").fetchall()
        self.conn.execute("ALTER TABLE semantic_facts RENAME TO semantic_facts_legacy")
        self.conn.executescript(
            """
            CREATE TABLE semantic_facts (
                user_id TEXT NOT NULL,
                fact_key TEXT NOT NULL DEFAULT 'general',
                fact TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT '',
                UNIQUE(user_id, fact_key)
            );
            """
        )
        now = _utc_now()
        for row in rows:
            key = _infer_fact_key(row["fact"])
            self.conn.execute(
                """
                INSERT OR IGNORE INTO semantic_facts (user_id, fact_key, fact, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (row["user_id"], key, row["fact"], now),
            )
        self.conn.execute("DROP TABLE IF EXISTS semantic_facts_legacy")

    def get_facts(self, user_id: str) -> List[str]:
        """Return all semantic facts for the user, newest updates first."""
        cur = self.conn.execute(
            """
            SELECT fact FROM semantic_facts
            WHERE user_id = ?
            ORDER BY updated_at DESC, fact_key ASC
            """,
            (user_id,),
        )
        return [row[0] for row in cur.fetchall()]

    def upsert_fact(self, user_id: str, fact_key: str, fact: str) -> None:
        """Insert or replace a keyed semantic fact."""
        self.conn.execute(
            """
            INSERT INTO semantic_facts (user_id, fact_key, fact, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, fact_key) DO UPDATE SET
                fact = excluded.fact,
                updated_at = excluded.updated_at
            """,
            (user_id, fact_key, fact.strip(), _utc_now()),
        )
        self.conn.commit()

    def add_turn(self, user_id: str, user_text: str, ai_text: str) -> None:
        """Append one conversation turn to episodic storage."""
        self.conn.execute(
            """
            INSERT INTO episodic_turns (user_id, user_text, ai_text, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, user_text.strip(), ai_text.strip(), _utc_now()),
        )
        self.conn.commit()
        self._trim_turns(user_id, max_turns=_max_episodic_turns())

    def get_recent_turns(self, user_id: str, limit: int | None = None) -> List[dict]:
        """Return recent turns oldest-first for prompt context."""
        limit = limit or _max_episodic_turns()
        cur = self.conn.execute(
            """
            SELECT user_text, ai_text, created_at FROM episodic_turns
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        )
        rows = list(cur.fetchall())
        rows.reverse()
        return [
            {"user": row["user_text"], "ai": row["ai_text"], "at": row["created_at"]}
            for row in rows
        ]

    def get_bounded_turns(
        self,
        user_id: str,
        *,
        max_turns: int | None = None,
        max_chars: int | None = None,
    ) -> List[dict]:
        """
        Recent turns that fit within turn and character limits.

        Drops oldest turns first so the model always sees the latest context.
        """
        turns = self.get_recent_turns(user_id, limit=max_turns or _max_episodic_turns())
        if not turns:
            return []

        char_budget = max_chars if max_chars is not None else _max_episodic_chars()

        def turn_chars(batch: List[dict]) -> int:
            return sum(len(t["user"]) + len(t["ai"]) + 16 for t in batch)

        while turns and turn_chars(turns) > char_budget:
            turns.pop(0)
        return turns

    def format_episodic_context(
        self,
        user_id: str,
        *,
        max_turns: int | None = None,
        max_chars: int | None = None,
    ) -> str:
        """Build a readable recent-conversation block for the LLM."""
        turns = self.get_bounded_turns(user_id, max_turns=max_turns, max_chars=max_chars)
        if not turns:
            legacy = self.get_episodic_summary_legacy(user_id)
            return legacy.strip()
        lines: list[str] = []
        for idx, turn in enumerate(turns, start=1):
            lines.append(f"[Turn {idx}] User: {turn['user']}")
            lines.append(f"[Turn {idx}] You: {turn['ai']}")
        return "\n".join(lines)

    def get_chat_messages(
        self,
        user_id: str,
        *,
        max_turns: int | None = None,
        max_chars: int | None = None,
    ) -> List[dict]:
        """Alternating user/assistant messages for chat APIs (excludes current turn)."""
        messages: list[dict] = []
        for turn in self.get_bounded_turns(user_id, max_turns=max_turns, max_chars=max_chars):
            messages.append({"role": "user", "content": turn["user"]})
            messages.append({"role": "assistant", "content": turn["ai"]})
        return messages

    def get_episodic_summary_legacy(self, user_id: str) -> str:
        cur = self.conn.execute(
            "SELECT summary FROM episodic_memory WHERE user_id = ?",
            (user_id,),
        )
        row = cur.fetchone()
        return row[0] if row else ""

    def _trim_turns(self, user_id: str, max_turns: int) -> None:
        self.conn.execute(
            """
            DELETE FROM episodic_turns
            WHERE user_id = ? AND id NOT IN (
                SELECT id FROM episodic_turns
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            """,
            (user_id, user_id, max_turns),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _max_episodic_turns() -> int:
    import os

    raw = os.getenv("EPISODIC_MAX_TURNS", "30").strip()
    try:
        return max(5, int(raw))
    except ValueError:
        return 30


def _max_episodic_chars() -> int:
    import os

    raw = os.getenv("EPISODIC_MAX_CHARS", "12000").strip()
    try:
        return max(1000, int(raw))
    except ValueError:
        return 12000


def _infer_fact_key(fact: str) -> str:
    lower = fact.lower()
    if "name" in lower:
        return "name"
    if "like" in lower or "love" in lower or "favorite" in lower:
        return "preference"
    if "live" in lower or "from" in lower:
        return "location"
    if "work" in lower or "job" in lower:
        return "work"
    return "general"


    return "general"


_NAME_BLOCKLIST = frozenset(
    {
        "fine",
        "good",
        "well",
        "okay",
        "ok",
        "here",
        "back",
        "done",
        "ready",
        "finished",
        "sorry",
        "happy",
        "sad",
        "tired",
        "busy",
        "free",
        "sure",
        "yes",
        "no",
    }
)


def extract_facts_from_transcript(transcript: str) -> List[tuple[str, str]]:
    """
    Extract structured semantic facts from user speech.

    @returns list of (fact_key, fact_sentence)
    """
    text = transcript.strip()
    if not text:
        return []

    facts: list[tuple[str, str]] = []
    seen_keys: set[str] = set()

    def add(key: str, sentence: str) -> None:
        if key in seen_keys:
            return
        sentence = sentence.strip().rstrip(".")
        if not sentence:
            return
        facts.append((key, f"{sentence}."))
        seen_keys.add(key)

    patterns: list[tuple[str, re.Pattern[str]]] = [
        (
            "name",
            re.compile(
                r"(?:remember[, ]+)?(?:that )?my name is ([A-Za-z][A-Za-z'-]{0,30})",
                re.I,
            ),
        ),
        ("name", re.compile(r"\bcall me ([A-Za-z][A-Za-z'-]{0,30})\b", re.I)),
        (
            "name",
            re.compile(r"\b(?:i'?m|i am) ([A-Za-z][A-Za-z'-]{0,30})(?:[,.!]|$)", re.I),
        ),
        (
            "preference",
            re.compile(
                r"\bmy favorite ([a-zA-Z\s]{2,30}) is ([^.!?]{1,60})",
                re.I,
            ),
        ),
        (
            "preference",
            re.compile(r"\bi (?:like|love|enjoy) ([^.!?]{2,80})", re.I),
        ),
        (
            "preference",
            re.compile(r"\bi (?:want to play|play) ([^.!?]{2,40})", re.I),
        ),
        (
            "location",
            re.compile(r"\bi(?:'m| am) from ([^.!?]{2,60})", re.I),
        ),
        (
            "location",
            re.compile(r"\bi live in ([^.!?]{2,60})", re.I),
        ),
        (
            "work",
            re.compile(r"\bi work (?:at|for) ([^.!?]{2,60})", re.I),
        ),
        (
            "remember",
            re.compile(
                r"\bremember (?:that )?(?:to )?([^.!?]{8,120})",
                re.I,
            ),
        ),
    ]

    for key, pattern in patterns:
        match = pattern.search(text)
        if not match:
            continue
        if key == "name" and len(match.groups()) == 1:
            name = match.group(1).strip()
            if name.lower() in _NAME_BLOCKLIST:
                continue
            add("name", f"User's name is {name}")
        elif key == "preference" and len(match.groups()) == 2:
            category, value = match.group(1).strip(), match.group(2).strip()
            add(f"preference_{category.lower().replace(' ', '_')}", f"User's favorite {category} is {value}")
        elif key == "preference" and len(match.groups()) == 1:
            value = match.group(1).strip()
            pref_key = "preference"
            if "play" in pattern.pattern:
                pref_key = "sport"
                add(pref_key, f"User wants to play {value}")
            else:
                add(pref_key, f"User likes {value}")
        elif key == "location":
            add("location", f"User is from {match.group(1).strip()}")
        elif key == "work":
            add("work", f"User works at {match.group(1).strip()}")
        elif key == "remember":
            snippet = match.group(1).strip()
            if snippet.lower().startswith(("it ", "this ", "that ", "very ")):
                continue
            add("remember", f"User asked to remember: {snippet}")

    return facts
