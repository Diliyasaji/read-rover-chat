"""
Cloud-only ChromaDB client to avoid SQLite dependencies in deployment.
This version uses ChromaDB CloudClient for proper authentication.
"""

import os
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# -------------------------------------------------------------
# CHROMA CLOUD CONFIGURATION
# -------------------------------------------------------------
CHROMA_API_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT") 
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE")

if not CHROMA_API_KEY or not CHROMA_TENANT or not CHROMA_DATABASE:
    raise RuntimeError(
        "Missing Chroma credentials. "
        "Set CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE in environment."
    )

# -------------------------------------------------------------
# CHROMADB CLOUD CLIENT
# -------------------------------------------------------------
def _get_client():
    """Get ChromaDB CloudClient instance"""
    try:
        import chromadb
        client = chromadb.CloudClient(
            api_key=CHROMA_API_KEY,
            tenant=CHROMA_TENANT,
            database=CHROMA_DATABASE
        )
        return client
    except ImportError:
        raise RuntimeError("chromadb package not installed. Run: pip install chromadb")
    except Exception as e:
        logger.error(f"Failed to create ChromaDB client: {e}")
        raise

# -------------------------------------------------------------
# COLLECTION OPERATIONS
# -------------------------------------------------------------
def get_collection(name: str):
    """Get or create collection"""
    try:
        client = _get_client()
        collection = client.get_or_create_collection(name=name)
        return collection
    except Exception as e:
        logger.error(f"Failed to get collection '{name}': {e}")
        raise

# -------------------------------------------------------------
# QUERY OPERATION
# -------------------------------------------------------------
def query(collection_name: str, embedding: List[float], n_results: int = 3) -> Dict[str, Any]:
    """Query collection using ChromaDB CloudClient"""
    try:
        collection = get_collection(collection_name)
        results = collection.query(
            query_embeddings=[embedding],
            n_results=n_results
        )
        return results
    except Exception as e:
        logger.error(f"Query failed on collection '{collection_name}': {e}")
        raise

# -------------------------------------------------------------
# UPSERT OPERATION  
# -------------------------------------------------------------
def upsert(collection_name: str, ids: List[str], embeddings: List[List[float]], 
          documents: List[str], metadatas: Optional[List[Dict]] = None) -> Dict[str, Any]:
    """Upsert documents using ChromaDB CloudClient"""
    try:
        collection = get_collection(collection_name)
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas or [{} for _ in ids]
        )
        return {"status": "ok", "count": len(ids)}
    except Exception as e:
        logger.error(f"Upsert failed for '{collection_name}': {e}")
        raise

# -------------------------------------------------------------
# HEALTH CHECK
# -------------------------------------------------------------
def health_check() -> Dict[str, Any]:
    """Health check using ChromaDB CloudClient"""
    try:
        client = _get_client()
        collections = client.list_collections()
        return {
            "status": "healthy",
            "collections": [c.name for c in collections]
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "error": str(e)}