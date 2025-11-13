"""Azure OpenAI client adapter."""
import os
from typing import List
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

_client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_version=os.environ.get("AZURE_OPENAI_API_VERSION","2024-05-01-preview"),
)
_EMBED_MODEL = os.environ["AZURE_OPENAI_EMBED_DEPLOYMENT"]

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
