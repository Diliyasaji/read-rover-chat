# tests/test_chat_route.py
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from app import app

client = TestClient(app)


def test_chat_endpoint_exists():
    """Ensure /v1/chat endpoint exists."""
    response = client.post("/v1/chat", json={"query": "Hello"})
    assert response.status_code != 404


def test_chat_request_validation():
    """Ensure invalid request bodies are rejected."""
    # Missing query
    r = client.post("/v1/chat", json={})
    assert r.status_code in (400, 422)

    # Valid
    r = client.post("/v1/chat", json={"query": "Hello"})
    assert r.status_code == 200


@patch("src.adapters.azure_openai.AzureOpenAIClient.chat_completion")
def test_chat_tool_answer(mock_llm):
    """
    Simulate LLM producing a final answer (no tool calls).
    """
    mock_llm.return_value = {
        "type": "message",
        "message": '''{
            "action": "answer",
            "content": "Hi! This is a test.",
            "sources": []
        }'''
    }

    r = client.post("/v1/chat", json={"query": "Hello"})
    assert r.status_code == 200

    data = r.json()
    assert data["answer"] == "Hi! This is a test."
    assert data["sources"] == []


@patch("src.adapters.azure_openai.AzureOpenAIClient.chat_completion")
def test_chat_tool_call_flow(mock_llm):
    """
    Simulate a tool call → backend executes tool → LLM returns final answer.
    """

    mock_llm.side_effect = [
        {
            "type": "message",
            "message": '''{
                "action": "call_tool",
                "tool": "sql_get_copy_count",
                "args": {"title": "Dune"}
            }'''
        },
        {
            "type": "message",
            "message": '''{
                "action": "answer",
                "content": "There are 3 copies available.",
                "sources": ["sql"]
            }'''
        }
    ]

    r = client.post("/v1/chat", json={"query": "How many copies of Dune?"})
    assert r.status_code == 200

    data = r.json()
    assert "copies" in data["answer"].lower()
    assert data["sources"] == ["sql"]
