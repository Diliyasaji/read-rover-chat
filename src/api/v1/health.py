"""Health check API routes."""
from fastapi import APIRouter
from src.adapters.vector_client import health_check
from src.core.models import SystemStatus
from src.core.config import settings
from src.core.logger import get_logger
from datetime import datetime

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health", response_model=SystemStatus)
async def get_health():
    """Comprehensive health check endpoint."""
    logger.debug("Health check requested")
    
    # Check ChromaDB
    chroma_health = health_check()
    
    # Check Azure OpenAI (basic connectivity)
    azure_status = {"status": "unknown"}
    try:
        from src.adapters.azure_openai import get_azure_client
        client = get_azure_client()
        # Simple embedding test to verify connectivity
        client.embed_texts(["health check"])
        azure_status = {"status": "healthy"}
    except Exception as e:
        logger.warning(f"Azure OpenAI health check failed: {e}")
        azure_status = {"status": "unhealthy", "error": str(e)}
    
    # Determine overall status
    overall_status = "healthy"
    if chroma_health.get("status") != "healthy" or azure_status.get("status") != "healthy":
        overall_status = "degraded"
    
    return SystemStatus(
        status=overall_status,
        service="readrover-chat-service",
        version=settings.app_version,
        timestamp=datetime.utcnow(),
        components={
            "chroma": chroma_health,
            "azure_openai": azure_status
        }
    )


@router.get("/health/simple")
async def get_simple_health():
    """Simple health check for load balancers."""
    return {"status": "ok"}
