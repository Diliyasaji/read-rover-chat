import os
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
    resp = _client.embeddings.create(model=_EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]
