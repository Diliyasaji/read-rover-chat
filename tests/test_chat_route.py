import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_chat_endpoint_exists():
    """Test that the chat endpoint exists."""
    response = client.post("/v1/chat", json={
        "query": "What is ReadRover?"
    })
    # This might fail if ChromaDB is not set up, but should at least not be 404
    assert response.status_code != 404

def test_chat_request_validation():
    """Test chat request validation."""
    # Test empty request
    response = client.post("/v1/chat", json={})
    assert response.status_code == 422  # Validation error
    
    # Test valid request structure
    response = client.post("/v1/chat", json={
        "query": "test query"
    })
    # Should not be a validation error
    assert response.status_code != 422
