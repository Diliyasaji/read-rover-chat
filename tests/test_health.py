import pytest
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/v1/health")
    assert r.status_code == 200
    data = r.json()

    assert "status" in data
    assert "components" in data
    assert "azure_openai" in data["components"]
    assert "chroma" in data["components"]
    assert data["status"] in ("healthy", "degraded")


def test_health_simple():
    r = client.get("/v1/health/simple")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
