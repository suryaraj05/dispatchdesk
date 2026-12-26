"""WebSocket event messages to the mic client (JSON text frames)."""

from __future__ import annotations

import json
from typing import Any, Protocol

from fastapi import WebSocket, WebSocketDisconnect

from voxgraph.transport.outbound import WsOutbound


class ClientSend(Protocol):
    async def send_text(self, text: str) -> None: ...


async def notify_client(
    target: WebSocket | WsOutbound | ClientSend,
    event_type: str,
    message: str,
    **extra: Any,
) -> None:
    """
    Send a JSON status/error event to the client over the WebSocket.

    Binary frames remain reserved for PCM audio.
    """
    payload = {"type": event_type, "message": message, **extra}
    try:
        if isinstance(target, WebSocket):
            await target.send_text(json.dumps(payload))
        else:
            await target.send_text(json.dumps(payload))
    except (WebSocketDisconnect, RuntimeError) as exc:
        print(f"[ws] could not notify client ({event_type}): {exc}", flush=True)


def parse_client_event(raw: str) -> dict | None:
    """Parse a JSON event frame from the server."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and data.get("type"):
        return data
    return None


def print_client_event(data: dict) -> None:
    """Print server events in the mic client terminal."""
    event_type = data.get("type", "")
    message = data.get("message", "")
    if event_type == "error":
        print(f"\n  ⚠ {message}\n", flush=True)
    elif event_type == "status":
        print(f"  · {message}", flush=True)
    elif event_type == "reply_text":
        print(f"  AI (text only): {message}", flush=True)
    else:
        print(f"  [{event_type}] {message}", flush=True)
