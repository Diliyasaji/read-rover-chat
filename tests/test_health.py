import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health_endpoint():
    """Test the health endpoint."""
    response = client.get("/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "service" in data
    assert data["service"] == "readrover-chat-service"

def test_health_includes_chroma():
    """Test that health check includes ChromaDB status."""
    response = client.get("/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "chroma" in data
    assert "status" in data["chroma"]
