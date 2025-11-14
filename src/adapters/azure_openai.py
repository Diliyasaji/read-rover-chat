import json
import httpx
from typing import List, AsyncGenerator, Sequence, Dict, Any, Optional
from src.core.config import settings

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

    def __init__(self):
        self.endpoint = settings.azure_openai_endpoint.rstrip("/")
        self.api_key = settings.azure_openai_api_key
        self.version = settings.azure_openai_api_version
        self.chat_deployment = settings.azure_openai_chat_deployment
        self.embed_deployment = settings.azure_openai_embed_deployment

        self._async_client = httpx.AsyncClient(timeout=None)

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
            else:
                payload["function_call"] = {"name": tool_choice}

        resp = httpx.post(
            self._chat_url(), headers=self._headers(), json=payload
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
