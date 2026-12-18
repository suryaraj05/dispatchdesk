"""Partial-update /config/apply, and the optional ADMIN_API_KEY guard on /config/* and /chaos.

These drive VoxGraph's real `apply_runtime_config` / `settings.reload`. The process environment is restored
(and VoxGraph's cached settings reloaded) after every test so nothing leaks into other tests.
"""
import os

import pytest
from fastapi.testclient import TestClient

from core.admin import ConfigPatch, merge_patch

PRESERVED = ("LLM_PROVIDER", "GOOGLE_API_KEY", "DEEPGRAM_API_KEY", "TTS_PROVIDER", "DEMO_MODE", "STT_ONLY", "SAVE_AUDIO",
             "OLLAMA_MODEL", "OLLAMA_BASE_URL", "ELEVENLABS_API_KEY", "ADMIN_API_KEY")


@pytest.fixture
def live_cfg(monkeypatch):
    """Known live config: Gemini on, demo mode off, a distinctive TTS. Restored afterwards."""
    from core.llm import ensure_voxgraph_importable

    ensure_voxgraph_importable()
    import voxgraph.core.settings as settings

    saved = {k: os.environ.get(k) for k in PRESERVED}
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key-original")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "deepgram-key-original")
    monkeypatch.setenv("TTS_PROVIDER", "deepgram")
    monkeypatch.setenv("DEMO_MODE", "0")
    monkeypatch.setenv("SAVE_AUDIO", "0")
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    settings.reload()
    yield settings
    for k, v in saved.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    settings.reload()


@pytest.fixture
def client(erp_url, tmp_path, monkeypatch, live_cfg):
    for name, fname in (("TELEMETRY_DB_PATH", "t.db"), ("HITL_DB_PATH", "h.db"), ("MNEMO_DB_PATH", "m.db")):
        monkeypatch.setenv(name, str(tmp_path / fname))
    monkeypatch.setenv("ERP_BASE_URL", erp_url)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)  # TestClient follows the shell proxy and then can't read its own app
    from core.server import create_app

    with TestClient(create_app()) as c:
        yield c


# ---------------------------------------------------------------- pure merge logic
def test_merge_patch_preserves_live_provider_unless_told_otherwise():
    assert merge_patch(ConfigPatch(), "gemini")["llmProvider"] == "gemini"
    assert merge_patch(ConfigPatch(), "gemini")["mode"] == "online"
    assert merge_patch(ConfigPatch(), "ollama")["mode"] == "local"  # preserved as-is, not forced either way
    assert merge_patch(ConfigPatch(mode="local"), "gemini")["llmProvider"] == "ollama"  # explicit mode wins
    assert merge_patch(ConfigPatch(mode="online"), "ollama")["llmProvider"] == "gemini"
    assert merge_patch(ConfigPatch(llmProvider="ollama"), "gemini")["llmProvider"] == "ollama"
    omitted = merge_patch(ConfigPatch(ttsProvider="none"), "gemini")
    assert omitted["ttsProvider"] == "none" and omitted["demoMode"] is None and omitted["googleApiKey"] is None


# ---------------------------------------------------------------- partial apply, end to end
def test_apply_with_only_tts_changes_only_tts(client, live_cfg):
    r = client.post("/config/apply", json={"ttsProvider": "none"}).json()
    assert r["ok"] and r["changed_fields"] == ["ttsProvider"]
    assert os.environ["TTS_PROVIDER"] == "none"
    assert os.environ["LLM_PROVIDER"] == "gemini"  # the old behaviour silently reset this to ollama
    assert os.environ["DEMO_MODE"] == "0" and os.environ["SAVE_AUDIO"] == "0"  # ...and these to their defaults
    assert os.environ["GOOGLE_API_KEY"] == "google-key-original" and os.environ["DEEPGRAM_API_KEY"] == "deepgram-key-original"
    assert r["before"]["llm"] == r["after"]["llm"] == "gemini"
    assert "google-key-original" not in str(r)


def test_apply_rotates_only_the_key_sent_and_never_echoes_it(client, live_cfg):
    r = client.post("/config/apply", json={"googleApiKey": "google-key-ROTATED"})
    assert r.status_code == 200 and "ROTATED" not in r.text
    assert os.environ["GOOGLE_API_KEY"] == "google-key-ROTATED" and live_cfg.GOOGLE_API_KEY == "google-key-ROTATED"
    assert os.environ["DEEPGRAM_API_KEY"] == "deepgram-key-original" and os.environ["LLM_PROVIDER"] == "gemini"
    assert client.post("/config/apply", json={"googleApiKey": "   "}).status_code == 200  # blank = keep
    assert os.environ["GOOGLE_API_KEY"] == "google-key-ROTATED"
    assert client.get("/health").json()["llm"].startswith("gemini:")  # the LLM client sees the change immediately


def test_explicit_mode_and_bad_values(client, live_cfg):
    assert client.post("/config/apply", json={"mode": "online"}).json()["after"]["llm"] == "gemini"
    assert client.post("/config/apply", json={"mode": "banana"}).status_code == 422
    assert client.post("/config/apply", json={"demoMode": True}).json()["changed_fields"] == ["demoMode"]
    assert os.environ["DEMO_MODE"] == "1" and os.environ["LLM_PROVIDER"] == "gemini"


# ---------------------------------------------------------------- optional admin key
def test_admin_key_unset_keeps_everything_open(client):
    assert client.get("/health").json()["admin_auth"] is False
    assert client.post("/config/apply", json={}).status_code == 200
    assert client.get("/chaos").status_code == 200  # proxied to the real ERP


def test_admin_key_guards_config_and_chaos_but_not_reads_or_the_console(client, monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "s3cret-admin")
    assert client.get("/health").json()["admin_auth"] is True
    for method, path, body in (("post", "/config/apply", {}), ("post", "/config/test", {}),
                               ("get", "/chaos", None), ("post", "/chaos", {"chaos_503_rate": 0})):
        for headers in ({}, {"X-Admin-Key": "wrong"}):
            r = getattr(client, method)(path, headers=headers, **({"json": body} if body is not None else {}))
            assert r.status_code == 401, (path, headers)
    good = {"X-Admin-Key": "s3cret-admin"}
    assert client.post("/config/apply", json={}, headers=good).status_code == 200
    assert client.get("/chaos", headers=good).json()["chaos_503_rate"] == 0.0
    assert client.post("/chaos", json={"chaos_delay_ms": 0}, headers=good).status_code == 200
    # what an operator needs while the key is set stays reachable
    assert client.get("/config/health").status_code == 200 and client.get("/console").status_code == 200


def test_the_erp_enforces_the_same_key_itself(tmp_path, monkeypatch):
    monkeypatch.setenv("ERP_DB_PATH", str(tmp_path / "erp.db"))
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    from legacy_erp.main import app

    with TestClient(app) as erp:
        assert erp.get("/chaos").status_code == 200  # unset: open
        monkeypatch.setenv("ADMIN_API_KEY", "k")
        assert erp.get("/chaos").status_code == 401 and erp.post("/chaos", json={}).status_code == 401
        assert erp.get("/chaos", headers={"X-Admin-Key": "k"}).status_code == 200
        assert erp.get("/health").status_code == 200 and erp.get("/shipments/by-order/ORD-8841").status_code == 200
