"""Azure OpenAI client adapter."""
import os
from typing import List
from openai import AzureOpenAI
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)

class AzureOpenAIClient:
    """Azure OpenAI client wrapper."""
    
    def __init__(self):
        self._client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            azure_endpoint=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
        )
        logger.info("Azure OpenAI client initialized")
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts."""
        try:
            response = self._client.embeddings.create(
                model=settings.azure_openai_embed_deployment,
                input=texts
            )
            embeddings = [d.embedding for d in response.data]
            logger.debug(f"Generated embeddings for {len(texts)} texts")
            return embeddings
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
    
    def chat_completion(self, messages: List[dict], temperature: float = None) -> str:
        """Generate chat completion."""
        try:
            response = self._client.chat.completions.create(
                model=settings.azure_openai_chat_deployment,
                messages=messages,
                temperature=temperature or settings.temperature,
            )
            content = response.choices[0].message.content
            logger.debug("Generated chat completion")
            return content
        except Exception as e:
            logger.error(f"Failed to generate chat completion: {e}")
            raise

def embed_texts(texts: list[str]) -> list[list[float]]:
    try:
        print(f"Embedding texts: {texts}")
        resp = _client.embeddings.create(model=_EMBED_MODEL, input=texts)
        print(f"Embedding response data count: {len(resp.data)}")
        if not resp.data:
            raise ValueError("No embedding data received from Azure OpenAI")
        return [d.embedding for d in resp.data]
    except Exception as e:
        print(f"Error in embed_texts: {e}")
        raise

# Global client instance
_client_instance = None

def get_azure_client() -> AzureOpenAIClient:
    """Get or create Azure OpenAI client instance."""
    global _client_instance
    if _client_instance is None:
        _client_instance = AzureOpenAIClient()
    return _client_instance

# Backward compatibility
def embed_texts(texts: List[str]) -> List[List[float]]:
    """Legacy function for backward compatibility."""
    return get_azure_client().embed_texts(texts)
