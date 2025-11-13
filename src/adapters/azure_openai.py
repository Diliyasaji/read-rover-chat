# src/adapters/azure_openai.py
import os
import logging
from typing import List, Optional
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()
logger = logging.getLogger(__name__)


class AzureOpenAIClientError(Exception):
    pass


class AzureOpenAIClient:

    def __init__(self):
        self.api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")

        self.chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
        self.embed_deployment = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large")

        if not (self.api_key and self.endpoint):
            raise AzureOpenAIClientError("Missing AZURE_OPENAI_API_KEY or AZURE_OPENAI_ENDPOINT")

        try:
            self.client = AzureOpenAI(
                api_key=self.api_key,
                azure_endpoint=self.endpoint,
                api_version=self.api_version
            )
        except Exception as e:
            raise AzureOpenAIClientError(f"Azure client initialization failed: {e}")

    # -------- Embeddings --------
    def embed_texts(self, texts: List[str]):
        try:
            resp = self.client.embeddings.create(
                model=self.embed_deployment,
                input=texts
            )
            return [item.embedding for item in resp.data]
        except Exception as e:
            logger.exception("Embedding failed: %s", e)
            raise

    # -------- Chat / Completion --------
    def chat(self, prompt: str, max_tokens: int = 256):
        """Supports optional max_tokens."""
        try:
            resp = self.client.chat.completions.create(
                model=self.chat_deployment,
                messages=[
                    {"role": "system", "content": "You are a helpful library assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=max_tokens
            )
            return resp.choices[0].message["content"]
        except Exception as e:
            logger.exception("Chat failed: %s", e)
            raise
