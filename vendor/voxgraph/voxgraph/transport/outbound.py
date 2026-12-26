"""Serialize WebSocket sends through one task (safe with concurrent receive)."""

from __future__ import annotations

import asyncio
from typing import Literal, Optional, Tuple, Union

from fastapi import WebSocket, WebSocketDisconnect

OutboundItem = Optional[Tuple[Literal["bytes", "text"], Union[bytes, str]]]


class WsOutbound:
    """
    Queue outbound WebSocket frames and send them from a single task.

    Starlette/uvicorn can drop or stall sends when receive_bytes runs in one
    task while send_bytes runs in another; this avoids that.
    """

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._queue: asyncio.Queue[OutboundItem] = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            kind, payload = item
            try:
                if kind == "bytes":
                    await self._websocket.send_bytes(payload)  # type: ignore[arg-type]
                else:
                    await self._websocket.send_text(payload)  # type: ignore[arg-type]
            except (WebSocketDisconnect, RuntimeError) as exc:
                print(f"[ws-out] send failed ({kind}): {exc}", flush=True)
                break

    async def send_bytes(self, pcm: bytes) -> None:
        if pcm:
            await self._queue.put(("bytes", pcm))

    async def send_text(self, text: str) -> None:
        if text:
            await self._queue.put(("text", text))

    async def close(self) -> None:
        await self._queue.put(None)
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
