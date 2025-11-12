from fastapi import APIRouter
from src.adapters.vector_client import health_check

router = APIRouter()

@router.get("/health")
async def get_health():
    """Health check endpoint that includes ChromaDB status."""
    chroma_health = health_check()
    return {
        "status": "healthy",
        "service": "readrover-chat-service",
        "chroma": chroma_health
    }
