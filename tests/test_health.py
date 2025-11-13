# tests/test_health.py
import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health_endpoint():
    r = client.get("/v1/health")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert "service" in data
