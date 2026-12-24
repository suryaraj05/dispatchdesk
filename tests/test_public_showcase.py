"""Public read-only routes and the offline observability no-op."""
import pytest
from fastapi.testclient import TestClient

from core.observability import observe, span, tracing_enabled, update_current


@pytest.fixture
def client(erp_url, tmp_path, monkeypatch):
    for name, fname in (("TELEMETRY_DB_PATH", "t.db"), ("HITL_DB_PATH", "h.db"), ("MNEMO_DB_PATH", "m.db")):
        monkeypatch.setenv(name, str(tmp_path / fname))
    monkeypatch.setenv("ERP_BASE_URL", erp_url)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    from core.server import create_app

    with TestClient(create_app()) as c:
        yield c


def test_healthz_is_plain_ok_with_no_provider_keys(client, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_evals_and_demo_are_read_only_html(client):
    for path in ("/evals", "/demo"):
        r = client.get(path)
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "never calls Gemini" in r.text
        assert "GOOGLE_API_KEY" not in r.text and "sk-" not in r.text
    assert client.get("/", follow_redirects=False).status_code == 302


def test_fde_docs_are_served(client):
    for name in ("scoping_doc.md", "runbook.md", "postmortem.md"):
        r = client.get(f"/fde/{name}")
        assert r.status_code == 200 and len(r.text) > 40


def test_observability_is_noop_without_langfuse_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert tracing_enabled() is False
    with span("handle_voice_turn", latency_ms=1) as s:
        s.update(metadata={"policy_code": "POLICY_OK"})
    update_current(circuit_breaker="closed")

    @observe("llm_response")
    def ping() -> str:
        return "ok"

    assert ping() == "ok"
