"""LLM access through VoxGraph's real provider layer (Gemini / Ollama), with measured time-to-first-token.

VoxGraph is not pip-installable (no pyproject), so it is imported from its repo path
(`VOXGRAPH_PATH`). Importing the package has VoxGraph's normal side effects: it loads its `.env`
and opens its own `voxgraph.db`. We reuse, not re-implement, `voxgraph.providers.llm`:
`ollama_token_stream` / `gemini_token_stream` both accept an arbitrary system prompt/prompt.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

_VENDOR_VOXGRAPH = Path(__file__).resolve().parent.parent / "vendor" / "voxgraph"
DEFAULT_VOXGRAPH_PATH = Path(
    os.getenv("VOXGRAPH_PATH")
    or (_VENDOR_VOXGRAPH if (_VENDOR_VOXGRAPH / "voxgraph" / "__init__.py").is_file()
        else r"C:\Users\ssury\OneDrive\Dokumentumok\Python_Learning\voxgraph")
)


def ensure_voxgraph_importable() -> Path:
    """Put the VoxGraph repo on sys.path (env `VOXGRAPH_PATH`, else vendored copy, else local checkout)."""
    root = Path(os.getenv("VOXGRAPH_PATH", DEFAULT_VOXGRAPH_PATH))
    if not (root / "voxgraph" / "__init__.py").is_file():
        raise RuntimeError(f"VoxGraph repo not found at {root}; set VOXGRAPH_PATH")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def voxgraph_available() -> bool:
    try:
        ensure_voxgraph_importable()
        return True
    except RuntimeError:
        return False


class MissingVoxGraphLLM:
    """Public /evals and /healthz can boot without VoxGraph. Live turns fail closed to HITL."""

    def describe(self) -> str:
        return "unavailable:voxgraph-missing"

    async def complete(self, system: str, messages: list[dict]) -> LLMResult:
        raise RuntimeError("VoxGraph is not installed; set VOXGRAPH_PATH for live turns")


@dataclass
class LLMResult:
    text: str
    ttft_ms: float | None  # None when the client cannot observe first-token time
    total_ms: float


class LLMClient(Protocol):
    async def complete(self, system: str, messages: list[dict]) -> LLMResult:
        """`messages` = alternating {"role": "user"|"assistant", "content": str}, last one is the user turn."""
        ...


class VoxGraphLLM:
    """Streams from VoxGraph's configured provider (`LLM_PROVIDER`: ollama | gemini)."""

    def __init__(
        self,
        provider: str | None = None,
        *,
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
    ):
        ensure_voxgraph_importable()
        from voxgraph.providers import llm as vox_llm  # noqa: PLC0415 - path must be set first

        self._vox = vox_llm
        # Explicit values are pinned; otherwise env is re-read on every call so VoxGraph's
        # `POST /config/apply` (which rewrites os.environ) takes effect without a restart.
        self._provider, self._base_url, self._model = provider, ollama_base_url, ollama_model

    @property
    def provider(self) -> str:
        return self._vox.resolve_llm_provider(self._provider or os.getenv("LLM_PROVIDER", "gemini"))

    @property
    def ollama_base_url(self) -> str:
        return self._base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    @property
    def ollama_model(self) -> str:
        return self._model or os.getenv("OLLAMA_MODEL", "llama3.2:1b")

    def describe(self) -> str:
        """'provider:model' as it would be used for the next call (for health output / benchmark labels)."""
        model = self.ollama_model if self.provider == "ollama" else os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return f"{self.provider}:{model}"

    def _stream(self, system: str, messages: list[dict]):
        if self.provider == "ollama":
            return self._vox.ollama_token_stream(
                base_url=self.ollama_base_url,
                model=self.ollama_model,
                system_prompt=system,
                chat_history=messages[:-1],
                transcript=messages[-1]["content"],
            )
        transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        return self._vox.gemini_token_stream(
            f"{system}\n\n{transcript}\nASSISTANT:",
            api_key=os.getenv("GOOGLE_API_KEY"),
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            fallbacks=("gemini-2.5-flash", "gemini-flash-latest"),
        )

    async def complete(self, system: str, messages: list[dict]) -> LLMResult:
        t0 = time.perf_counter()
        ttft: float | None = None
        parts: list[str] = []
        async for token in self._stream(system, messages):
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000.0
            parts.append(token)
        return LLMResult("".join(parts), ttft, (time.perf_counter() - t0) * 1000.0)
