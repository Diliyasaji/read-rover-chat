# src/api/v1/health.py

from fastapi import APIRouter
from src.adapters.vector_client import VectorClient

router = APIRouter()

@router.get("/health")
async def get_health():
    """Health check endpoint including ChromaDB status."""
    vector = VectorClient()
    chroma_health = vector.health()

    return {
        "status": "healthy",
        "service": "readrover-chat-service",
        "chroma": chroma_health
    }
