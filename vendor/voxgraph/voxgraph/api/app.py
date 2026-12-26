"""FastAPI application factory and HTTP routes."""

from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from voxgraph.api.config import router as config_router
from voxgraph.providers.llm import warm_ollama
from voxgraph.core import settings


def create_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(config_router)

    @app.get("/")
    async def root():
        if settings.STATIC_DIR.is_dir():
            return RedirectResponse(url="/try/")
        return {
            "service": "voxgraph",
            "websocket": "/audio",
            "health": "/config/health",
            "demo_ui": "Build demo UI: cd demo && npm install && npm run build",
        }

    if settings.STATIC_DIR.is_dir():
        app.mount("/try", StaticFiles(directory=settings.STATIC_DIR, html=True), name="try")

    @app.on_event("startup")
    async def startup_warm_ollama() -> None:
        if settings._active_llm == "ollama":
            asyncio.create_task(
                warm_ollama(base_url=settings.OLLAMA_BASE_URL, model=settings.OLLAMA_MODEL)
            )

    return app


app = create_app()
