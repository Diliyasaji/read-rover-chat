# src/api/v1/health.py
from fastapi import APIRouter
from datetime import datetime
from src.adapters.vector_client import health_check
from src.adapters.azure_openai import AzureOpenAIClient
from src.adapters.vector_client_deployment import health_check
from src.core.models import SystemStatus
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health", response_model=SystemStatus)
async def get_health():
    """Comprehensive health check endpoint."""
    logger.debug("Health check requested")
    
    # Check ChromaDB
    chroma_health = health_check()
    
    # Check Azure OpenAI (basic connectivity and embedding dimensions)
    azure_status = {"status": "unknown"}
    try:
        from src.adapters.azure_openai import embed_texts, _EMBED_MODEL, _initialize_client
        # Initialize client to get model info
        _initialize_client()
        # Simple embedding test to verify connectivity and get dimensions
        test_embedding = embed_texts(["health check"])
        azure_status = {
            "status": "healthy",
            "embedding_model": _EMBED_MODEL,
            "embedding_dimensions": len(test_embedding[0]) if test_embedding else 0
        }
    except Exception as e:
        logger.exception("Azure OpenAI health check failed")
        azure_status = {"status": "unhealthy", "error": str(e)}

    overall = "healthy"
    if chroma_health.get("status") != "healthy" or azure_status["status"] != "healthy":
        overall = "degraded"

    return SystemStatus(
        status=overall,
        service="readrover-chat-service",
        version=settings.app_version,
        timestamp=datetime.utcnow(),
        components={
            "chroma": chroma_health,
            "azure_openai": azure_status,
        }
    )


@router.get("/health/simple")
async def simple():
    return {"status": "ok"}
