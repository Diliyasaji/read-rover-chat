# src/api/v1/health.py
from fastapi import APIRouter
from datetime import datetime
from src.adapters.vector_client import health_check
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.models import SystemStatus
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health", response_model=SystemStatus)
async def get_health():
    """
    Full system health check:
    - Chroma vector DB
    - Azure OpenAI (embedding test)
    - Service metadata
    """

    chroma = health_check()

    try:
        client = AzureOpenAIClient()
        client.embed_texts(["health check"])
        azure = {"status": "healthy"}
    except Exception as e:
        logger.exception("Azure OpenAI health check failed")
        azure = {"status": "unhealthy", "error": str(e)}

    overall = "healthy"
    if chroma.get("status") != "healthy" or azure["status"] != "healthy":
        overall = "degraded"

    return SystemStatus(
        status=overall,
        service="readrover-chat-service",
        version=settings.app_version,
        timestamp=datetime.utcnow(),
        components={
            "chroma": chroma,
            "azure_openai": azure,
        }
    )


@router.get("/health/simple")
async def simple():
    return {"status": "ok"}
