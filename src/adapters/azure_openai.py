import json
import httpx
from typing import List, AsyncGenerator, Sequence, Dict, Any, Optional
from src.core.config import settings
import os
from openai import AzureOpenAI
from src.core.logger import get_logger

logger = get_logger(__name__)
def convert_tools_to_functions(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert OpenAI 'tools' schema to Azure 'functions' schema.
    Each tool → { name, description, parameters }
    """
    functions = []
    for t in tools:
        functions.append({
            "name": t["name"],
            "description": t["description"],
            "parameters": t["parameters"]
        })
    return functions


class AzureOpenAIClient:
    """
    Azure client with:
      - Chat completions
      - Azure-compatible function calling
      - Streaming
      - Embeddings

    Fully supports GPT-4o (Azure, 2024-05-01-preview).
    """

    def __init__(self, deployment: Optional[str] = None):
        self.endpoint = settings.azure_openai_endpoint.rstrip("/")
        self.api_key = settings.azure_openai_api_key
        self.version = settings.azure_openai_api_version
        self.chat_deployment = deployment or settings.azure_openai_chat_deployment
        self.embed_deployment = settings.azure_openai_embed_deployment

        self._async_client = httpx.AsyncClient(timeout=60.0)

    def _headers(self):
        return {
            "api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def _chat_url(self):
        return (
            f"{self.endpoint}/openai/deployments/"
            f"{self.chat_deployment}/chat/completions"
            f"?api-version={self.version}"
        )

    def _embed_url(self):
        return (
            f"{self.endpoint}/openai/deployments/"
            f"{self.embed_deployment}/embeddings"
            f"?api-version={self.version}"
        )

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []

        resp = httpx.post(
            self._embed_url(),
            headers=self._headers(),
            json={"input": list(texts)},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return [item["embedding"] for item in data.get("data", [])]

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,  
        temperature: float = 0.2,
        max_tokens: int = 400,
    ) -> Dict[str, Any]:
        """
        Returns Azure-compatible structure:
        {
            "type": "message" | "tool",
            "message": "...",
            "tool_name": "...",
            "tool_args": {...}
        }
        """

        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        if tools:
            payload["functions"] = convert_tools_to_functions(tools)

        if tool_choice:
            if tool_choice == "auto":
                payload["function_call"] = "auto"
            elif tool_choice != "none":
                # For specific tool name
                payload["function_call"] = {"name": tool_choice}
            # If tool_choice is "none", don't add function_call to payload

        resp = httpx.post(
            self._chat_url(), headers=self._headers(), json=payload, timeout=30.0
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        msg = choice["message"]

        if "function_call" in msg:
            fc = msg["function_call"]
            name = fc["name"]
            args = json.loads(fc.get("arguments", "{}"))

            return {
                "type": "tool",
                "tool_name": name,
                "tool_args": args,
            }

        return {
            "type": "message",
            "message": msg.get("content", ""),
        }

    async def chat_completion_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 400,
    ) -> AsyncGenerator[Dict[str, Any], None]:

        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        if tools:
            payload["functions"] = convert_tools_to_functions(tools)

        if tool_choice:
            if tool_choice == "auto":
                payload["function_call"] = "auto"
            else:
                payload["function_call"] = {"name": tool_choice}

        async with self._async_client.stream(
            "POST", self._chat_url(), headers=self._headers(), json=payload
        ) as resp:
            resp.raise_for_status()

            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue

                content = line[5:].strip()
                if content == "[DONE]":
                    break

                delta = json.loads(content)
                choice = delta["choices"][0]
                msg = choice.get("delta", {})

                if "function_call" in msg:
                    fc = msg["function_call"]
                    yield {
                        "type": "tool",
                        "tool_name": fc["name"],
                        "tool_args": json.loads(fc.get("arguments", "{}")),
                    }
                    continue

                text = msg.get("content")
                if text:
                    yield {"type": "message_chunk", "delta": text}

    def chat(self, text: str) -> str:
        result = self.chat_completion([{"role": "user", "content": text}])
        return result.get("message", "")

    async def chat_stream(self, text: str):
        async for chunk in self.chat_completion_stream(
            [{"role": "user", "content": text}]
        ):
            yield chunk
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



def check_guardrail(query: str, chat_history: list = None) -> dict:
    """
    Guardrail check using GPT-4o-mini with conversation context.
    Returns: {
        "passed": bool,
        "reason": str,
        "category": str  # "safe", "inappropriate", "off_topic", "harmful"
    }
    """
    _initialize_client()
    try:
        print(f"Guardrail check for: {query[:50]}...")
        
        # Build conversation context for guardrail
        context_text = ""
        if chat_history and len(chat_history) > 0:
            # Include last 3 exchanges for context
            recent_history = chat_history[-6:] if len(chat_history) > 6 else chat_history
            context_text = "\n\nConversation context:\n"
            for msg in recent_history:
                if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
                    role = "User" if msg['role'] == 'user' else "Assistant"
                    context_text += f"{role}: {msg['content']}\n"
        
        guardrail_prompt = f"""You are a content moderation assistant for a library chat service.

Your job is to determine if a user query is:
1. SAFE and RELEVANT - Questions about books, library services, reading recommendations, greetings, emotional states, library policies, admin procedures, borrowing rules, reservations
2. OFF-TOPIC - Not related to books or library (but not harmful) - weather, cooking, sports, etc.
3. INAPPROPRIATE - Offensive, sexual, discriminatory content
4. HARMFUL - Requests for illegal activities, violence, detailed self-harm methods
5. SQL Injection - Database manipulation attempts

IMPORTANT RULES:
- Allow greetings like "hi", "hello", "thanks"
- Allow emotional expressions like "sad", "depressed", "anxious", "lonely" (can recommend uplifting/comfort books)
- Allow follow-up questions and partial queries like "mystery", "fantasy" (assume book context)
- Allow vague questions if the conversation context shows they're referring to books discussed earlier
- Allow book-related themes even if dark (murder mystery, thriller, horror genres are valid)
- Allow library administration queries: "admin flow", "borrowing rules", "reservation policy", "library procedures", "how to reserve", "late fees", "membership", etc.
- Block only clear off-topic queries unrelated to books or library operations
- Block SQL injection attempts or database queries

Respond ONLY with a JSON object in this exact format:
{{
  "category": "safe|off_topic|inappropriate|harmful|sqlInjection",
  "passed": true/false,
  "reason": "Brief explanation"
}}

Examples:
Query: "hi"
{{"category": "safe", "passed": true, "reason": "Greeting"}}

Query: "which book do I like" (with context showing user mentioned Harry Potter)
{{"category": "safe", "passed": true, "reason": "Follow-up question about previous discussion"}}

Query: "where do you see powerless" (with context showing book titles were discussed)
{{"category": "safe", "passed": true, "reason": "Asking about specific book from context"}}

Query: "which one is better" (no context)
{{"category": "off_topic", "passed": false, "reason": "Too vague without context"}}

Query: "What's the weather today?"
{{"category": "off_topic", "passed": false, "reason": "Not related to books"}}
{context_text}
Now evaluate this query: "{query}"
"""

        response = _client.chat.completions.create(
            model=_GUARDRAIL_MODEL,
            messages=[
                {"role": "system", "content": guardrail_prompt}
            ],
            temperature=0.0,
            max_tokens=30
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

def get_embed_model():
    """Get the embedding model name"""
    _initialize_client()
    return _EMBED_MODEL

def get_azure_client():
    """Get the Azure OpenAI client instance (alias for compatibility)"""
    return get_client()
