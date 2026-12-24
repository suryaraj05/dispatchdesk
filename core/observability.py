"""Langfuse / OpenTelemetry spans for one DispatchDesk turn.

If LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is unset, every helper is a silent no-op:
no SDK import, no network, no extra threads. pytest and Cloud Run cold starts stay offline.
Tracing failures never raise into a live call.
"""
from __future__ import annotations

import inspect
import os
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Iterator


def tracing_enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


class _Noop:
    def update(self, **_: Any) -> None:
        return None

    def __enter__(self) -> "_Noop":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


_NOOP = _Noop()


@contextmanager
def span(name: str, **metadata: Any) -> Iterator[Any]:
    """Open `name` as the current observation. Nested `span()` calls become children."""
    if not tracing_enabled():
        yield _NOOP
        return
    try:
        from langfuse import get_client  # noqa: PLC0415 - import only when keys exist
        cm = get_client().start_as_current_observation(
            as_type="span", name=name, metadata=metadata or None
        )
    except Exception:  # noqa: BLE001 - tracing setup must never fail a caller turn
        yield _NOOP
        return
    with cm as obs:
        yield obs


def update_current(**metadata: Any) -> None:
    """Attach latency / policy / breaker fields to the open span, if tracing is on."""
    if not tracing_enabled() or not metadata:
        return
    try:
        from langfuse import get_client  # noqa: PLC0415
        get_client().update_current_span(metadata=metadata)
    except Exception:  # noqa: BLE001
        return


def observe(name: str | None = None) -> Callable:
    """Decorator matching Langfuse `@observe`. No-op wrapper when keys are unset."""

    def deco(fn: Callable) -> Callable:
        label = name or fn.__name__
        if inspect.iscoroutinefunction(fn):
            @wraps(fn)
            async def awrapper(*args: Any, **kwargs: Any) -> Any:
                with span(label):
                    return await fn(*args, **kwargs)
            return awrapper

        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with span(label):
                return fn(*args, **kwargs)
        return wrapper

    return deco
