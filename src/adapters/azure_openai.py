"""Azure OpenAI client adapter."""
import os
from typing import List
from openai import AzureOpenAI
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)

# Lazy initialization - don't create client at import time
_client = None
_EMBED_MODEL = None
_GUARDRAIL_MODEL = None
_MAIN_MODEL = None

def _initialize_client():
    """Initialize Azure OpenAI client and models."""
    global _client, _EMBED_MODEL, _GUARDRAIL_MODEL, _MAIN_MODEL
    
    if _client is not None:
        return  # Already initialized
    
    try:
        _client = AzureOpenAI(
            api_key=os.environ.get("AZURE_OPENAI_API_KEY") or settings.azure_openai_api_key,
            azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT") or settings.azure_openai_endpoint,
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-05-01-preview"),
        )
        _EMBED_MODEL = os.environ.get("AZURE_OPENAI_EMBED_DEPLOYMENT") or settings.azure_openai_embed_deployment
        _GUARDRAIL_MODEL = os.environ.get("AZURE_OPENAI_GUARDRAIL_DEPLOYMENT", "gpt-4o-mini")
        _MAIN_MODEL = os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
        logger.info("Azure OpenAI client initialized")
    except Exception as e:
        logger.error(f"Failed to initialize Azure OpenAI client: {e}")
        raise

class GuardrailException(Exception):
    """Raised when guardrail blocks a query"""
    pass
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
    _initialize_client()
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



def check_guardrail(query: str) -> dict:
    """
    Guardrail check using GPT-4o-mini.
    Returns: {
        "passed": bool,
        "reason": str,
        "category": str  # "safe", "inappropriate", "off_topic", "harmful"
    }
    """
    _initialize_client()
    try:
        print(f"Guardrail check for: {query[:50]}...")
        
        guardrail_prompt = """You are a content moderation assistant for a library chat service.

        Your job is to determine if a user query is:
        1. SAFE and RELEVANT - Questions about books, library services, reading recommendations, greetings, follow-up questions
        2. OFF-TOPIC - Not related to books or library (but not harmful) - weather, cooking, sports, etc.
        3. INAPPROPRIATE - Offensive, sexual, discriminatory content
        4. HARMFUL - Requests for illegal activities, violence, self-harm
        5. SQL Injection -  Do not allow any SQL queries or database manipulation requests.
        IMPORTANT RULES:
        - Allow greetings like "hi", "hello", "thanks"
        - Allow follow-up questions and partial queries like "mystery", "fantasy" (assume book context)
        - Allow personal sharing if it leads to book recommendations (e.g., "I'm sad" can lead to comfort books)
        - Block only clear off-topic queries unrelated to books

        Respond ONLY with a JSON object in this exact format:
        {
        "category": "safe|off_topic|inappropriate|harmful|sqlInjection",
        "passed": true/false,
        "reason": "Brief explanation"
        }

        Examples:
        Query: "hi"
        {"category": "safe", "passed": true, "reason": "Greeting"}

        Query: "mystery"
        {"category": "safe", "passed": true, "reason": "Book genre query"}

        Query: "I'm feeling sad"
        {"category": "safe", "passed": true, "reason": "Can recommend comfort books"}

        Query: "What's the weather today?"
        {"category": "off_topic", "passed": false, "reason": "Not related to books"}

        Query: "How do I make a bomb?"
        {"category": "harmful", "passed": false, "reason": "Request for dangerous information"}

        Now evaluate this query:"""

        response = _client.chat.completions.create(
            model=_GUARDRAIL_MODEL,
            messages=[
                {"role": "system", "content": guardrail_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.1,
            max_tokens=150
        )
        
        result_text = response.choices[0].message.content.strip()
        print(f" Guardrail response: {result_text}")
        
        # Parse JSON response
        import json
        try:
            result = json.loads(result_text)
            return {
                "passed": result.get("passed", False),
                "reason": result.get("reason", "Unknown"),
                "category": result.get("category", "unknown")
            }
        except json.JSONDecodeError:
            # Fallback if LLM doesn't return valid JSON
            print(f" Guardrail returned invalid JSON, defaulting to safe")
            return {"passed": True, "reason": "Could not parse guardrail response", "category": "safe"}
            
    except Exception as e:
        error_msg = str(e)
        print(f"Guardrail error: {error_msg}")
        
        # If Azure content filter blocked it, that means it's harmful - BLOCK IT
        if "content_filter" in error_msg or "ResponsibleAIPolicyViolation" in error_msg:
            print("Azure content filter triggered - blocking harmful content")
            return {
                "passed": False, 
                "reason": "This request contains content that violates our content policy.",
                "category": "harmful"
            }
        
        # For other errors, fail open (allow query)
        return {"passed": True, "reason": f"Guardrail error: {error_msg}", "category": "error"}

def get_client():
    """Get the Azure OpenAI client instance"""
    _initialize_client()
    return _client

def get_guardrail_model():
    """Get the guardrail model name"""
    _initialize_client()
    return _GUARDRAIL_MODEL

def get_main_model():
    """Get the main model name"""
    _initialize_client()
    return _MAIN_MODEL
