"""The HTTP surface the benchmark runner and the runbook rely on, against the real app wiring.

Only paths that need no language model are driven here (a human-handoff turn is decided in Python before
any LLM call); model-dependent behaviour is covered in test_phase2_pipeline.py and the live benchmark.
"""
import pytest
from fastapi.testclient import TestClient



@pytest.fixture
def client(erp_url, tmp_path, monkeypatch):
    for name, fname in (("TELEMETRY_DB_PATH", "t.db"), ("HITL_DB_PATH", "h.db"), ("MNEMO_DB_PATH", "m.db")):
        monkeypatch.setenv(name, str(tmp_path / fname))
    monkeypatch.setenv("ERP_BASE_URL", erp_url)
    from core.server import create_app

    with TestClient(create_app()) as c:
        yield c


def test_session_turn_close_and_ticket_lifecycle_over_http(client):
    health = client.get("/health").json()
    assert health["ok"] and health["erp_circuit"] == "closed" and ":" in health["llm"]

    opened = client.post("/sessions", json={"phone": "+91 98765-43210"}).json()
    sid = opened["session_id"]
    assert opened["verified"]["verified_phone"] == "9876543210" and opened["phone_masked"] == "******3210"

    turn = client.post(f"/sessions/{sid}/turns", json={"utterance": "I want to talk to a human, about ORD-8841"}).json()
    assert turn["handoff"] and turn["turn"]["path"] == "human_handoff"

    rows = client.get("/telemetry/turns", params={"session_id": sid}).json()
    assert [r["path"] for r in rows] == ["human_handoff"] and rows[0]["mnemo_recall_ms"] is not None

    (ticket,) = client.get("/tickets", params={"status": "OPEN"}).json()
    assert ticket["reason_code"] == "CALLER_REQUESTED_HUMAN"
    assert client.post(f"/tickets/{ticket['ticket_id']}/resolve").json()["status"] == "RESOLVED"
    assert client.post(f"/tickets/{ticket['ticket_id']}/resolve").status_code == 404  # already resolved
    assert client.get("/tickets", params={"status": "OPEN"}).json() == []

    closed = client.delete(f"/sessions/{sid}").json()
    assert "facts_written" in closed
    assert client.delete(f"/sessions/{sid}").status_code == 404
    assert client.post(f"/sessions/{sid}/turns", json={"utterance": "hello"}).status_code == 404


def test_input_validation_and_voxgraph_config_router_is_mounted(client):
    sid = client.post("/sessions", json={}).json()["session_id"]  # anonymous caller is allowed
    assert client.post(f"/sessions/{sid}/turns", json={"utterance": ""}).status_code == 422
    assert client.post(f"/sessions/{sid}/turns", json={"utterance": "x" * 2001}).status_code == 422
    cfg = client.get("/config/health").json()  # VoxGraph's router, used for key rotation (see docs/RUNBOOK.md)
    assert {"llm", "deepgram", "google"} <= set(cfg)
    assert not any(isinstance(v, str) and len(v) > 20 for v in cfg.values())  # reports presence, never key material
