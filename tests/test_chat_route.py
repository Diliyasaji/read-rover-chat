# tests/test_chat_route.py
import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_chat_endpoint_exists():
    """Test that the chat endpoint exists."""
    response = client.post("/v1/chat", json={
        "query": "What is ReadRover?"
    })
    assert response.status_code != 404

def test_chat_request_validation():
    """Test chat request validation."""
    response = client.post("/v1/chat", json={})
    assert response.status_code == 422
    
    response = client.post("/v1/chat", json={
        "query": "test query"
    })
    assert response.status_code != 422
