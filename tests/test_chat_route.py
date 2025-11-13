# tests/test_chat_route.py
import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_chat_endpoint_exists():
    payload = {
        "user_message": "Do you have books about machine learning?"
    }
    r = client.post("/v1/chat", json=payload, headers={"X-User-Role": "USER"})
    # Endpoint should exist and not be 404
    assert r.status_code != 404

def test_chat_validation():
    # missing required field user_message -> should 422
    r = client.post("/v1/chat", json={}, headers={"X-User-Role": "USER"})
    assert r.status_code == 422
