"""``python -m voxgraph`` — run the voice server locally."""

from __future__ import annotations

import uvicorn

from voxgraph import app
from voxgraph.core import settings


def main() -> None:
    mode = "STT only" if settings.stt_only_mode() else "full pipeline (STT + LLM + TTS)"
    demo = " | DEMO_MODE (low latency)" if settings.demo_mode() else ""
    print(
        f"VoxGraph starting — {mode}{demo} | "
        f"debounce={settings.debounce_sec()}s endpointing={settings.deepgram_endpointing_ms()}ms"
    )
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
