import pytest
from fastapi.testclient import TestClient

from app import api as api_mod
from app.config import get_settings

H = {"X-API-Key": "test-key"}


@pytest.fixture
def client():
    api_mod._hits.clear()
    with TestClient(api_mod.app) as c:
        yield c


def test_health_is_public_and_leaks_no_secrets(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert "key" not in r.text.lower()


def test_auth_required(client):
    assert client.post("/v1/plan", json={"query": "Send rice from Guwahati to Tawang"}).status_code == 401
    assert client.post("/v1/plan", json={"query": "x" * 10}, headers={"X-API-Key": "wrong"}).status_code == 401


def test_input_validation(client):
    assert client.post("/v1/plan", json={"query": "x" * 600}, headers=H).status_code == 422
    assert client.get("/v1/shipments/not-an-id", headers=H).status_code == 422
    assert client.post("/v1/alerts", json={"location": "Moon", "lat": 0, "lon": 0}, headers=H).status_code == 422


def test_plan_and_shipment_lifecycle(client):
    r = client.post("/v1/plan", json={"query": "Send 5 tonnes of rice from Guwahati to Tawang"}, headers=H)
    assert r.status_code == 200
    body = r.json()
    sid = body["plan"]["shipment_id"]
    assert body["plan"]["status"] == "PLANNED" and body["trace"]
    assert r.headers["X-Content-Type-Options"] == "nosniff"

    assert client.get(f"/v1/shipments/{sid}", headers=H).json()["status"] == "PLANNED"
    # invalid transition -> 409
    assert client.post(f"/v1/shipments/{sid}/status", json={"status": "DELIVERED"}, headers=H).status_code == 409
    assert client.post(f"/v1/shipments/{sid}/status", json={"status": "DISPATCHED"}, headers=H).status_code == 200
    assert any(s["id"] == sid for s in client.get("/v1/shipments", headers=H).json())


def test_alerts_simulation(client):
    r = client.post("/v1/alerts", headers=H, json={"location": "Test slide", "lat": 26.0, "lon": 92.0,
                                                     "edges": [["Guwahati", "Shillong"]], "description": "test"})
    assert r.status_code == 201
    aid = r.json()["alert_id"]
    assert client.patch(f"/v1/alerts/{aid}", json={"active": False}, headers=H).json()["active"] is False


def test_metrics_and_graph(client):
    client.post("/v1/plan", json={"query": "Send 1 t rice from Guwahati to Shillong"}, headers=H)
    m = client.get("/v1/metrics", headers=H).json()
    assert m["counters"]["requests.total"] >= 1
    assert "agent.logistics_planner.intake" in m["latency"]
    assert "planner_intake" in client.get("/v1/graph", headers=H).json()["mermaid"]


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "rate_limit_per_minute", 2)
    for _ in range(2):
        assert client.get("/v1/places", headers=H).status_code == 200
    assert client.get("/v1/places", headers=H).status_code == 429
