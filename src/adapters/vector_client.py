# src/adapters/vector_client.py
import logging
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv
from chromadb import Client

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "readrover-knowledge"


class VectorClientError(Exception):
    pass


class VectorClient:

    def __init__(self):
        try:
            self._client = Client()
            logger.info("ChromaDB initialized (simple client)")
        except Exception as e:
            logger.exception("ChromaDB init failed: %s", e)
            raise VectorClientError(e)

    # ------------------ COLLECTION ------------------
    def get_collection(self, name: Optional[str] = None):
        try:
            return self._client.get_or_create_collection(name or DEFAULT_COLLECTION)
        except Exception as e:
            logger.exception("Collection get failed: %s", e)
            raise

    # ------------------ QUERY ------------------
    def query(self, embedding: List[float], collection_name=None, n_results=5):
        try:
            col = self.get_collection(collection_name)
            return col.query(query_embeddings=[embedding], n_results=n_results)
        except Exception as e:
            logger.exception("Query failed: %s", e)
            raise

    # ------------------ UPSERT ------------------
    def upsert(self, ids, docs, embeddings, metas=None, collection_name=None):
        try:
            col = self.get_collection(collection_name)
            col.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=docs,
                metadatas=metas or [{} for _ in ids]
            )
        except Exception as e:
            logger.exception("Upsert failed: %s", e)
            raise

    # ------------------ HEALTH ------------------
    def health(self):
        try:
            colls = self._client.list_collections()
            return {
                "status": "healthy",
                "collections": [c.name for c in colls]
            }
        except Exception as e:
            logger.exception("Health check failed: %s", e)
            return {"status": "unhealthy", "error": str(e)}
