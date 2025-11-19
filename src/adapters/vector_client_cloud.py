"""
HTTP-only ChromaDB client to avoid SQLite dependencies in deployment.
This version uses direct HTTP requests to ChromaDB Cloud API without importing chromadb package.
"""

import os
import logging
import httpx
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# -------------------------------------------------------------
# CHROMA CLOUD CONFIGURATION  
# -------------------------------------------------------------
CHROMA_API_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT") 
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE")
CHROMA_BASE_URL = "https://api.trychroma.com"

if not CHROMA_API_KEY or not CHROMA_TENANT or not CHROMA_DATABASE:
    raise RuntimeError(
        "Missing Chroma credentials. "
        "Set CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE in environment."
    )

# -------------------------------------------------------------
# HTTP CLIENT HELPERS
# -------------------------------------------------------------
def _get_headers():
    """Get headers for ChromaDB Cloud API"""
    return {
        "Authorization": f"Bearer {CHROMA_API_KEY}",
        "X-Chroma-Token": CHROMA_API_KEY,  # ChromaDB Cloud requires both headers
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

def _get_base_url():
    """Get base URL for ChromaDB Cloud API"""
    return f"{CHROMA_BASE_URL}/api/v2/tenants/{CHROMA_TENANT}/databases/{CHROMA_DATABASE}"

# -------------------------------------------------------------
# COLLECTION OPERATIONS
# -------------------------------------------------------------
def _get_collection_id(name: str) -> str:
    """Get collection ID by name"""
    try:
        url = f"{_get_base_url()}/collections"
        headers = _get_headers()
        
        with httpx.Client(timeout=30.0) as client:
            # Use GET to list collections
            response = client.get(url, headers=headers)
            response.raise_for_status()
            collections = response.json()
            
            for col in collections:
                if col.get("name") == name:
                    return col["id"]
            
            # Collection not found, try to create it
            payload = {
                "name": name,
                "metadata": {"source": "readrover"}
            }
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()["id"]
            
    except Exception as e:
        logger.error(f"Failed to get collection '{name}': {e}")
        raise

def get_collection(name: str):
    """Get collection (returns collection ID for compatibility)"""
    return _get_collection_id(name)

# -------------------------------------------------------------
# QUERY OPERATION
# -------------------------------------------------------------
def query(collection_name: str, embedding: List[float], n_results: int = 3) -> Dict[str, Any]:
    """Query collection via HTTP API"""
    try:
        collection_id = _get_collection_id(collection_name)
        url = f"{_get_base_url()}/collections/{collection_id}/query"
        
        payload = {
            "query_embeddings": [embedding],
            "n_results": n_results
        }
        
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, json=payload, headers=_get_headers())
            response.raise_for_status()
            return response.json()
            
    except Exception as e:
        logger.error(f"Query failed on collection '{collection_name}': {e}")
        raise

def query_collection_by_text(collection_name: str, text: str, embed_fn, top_k: int = 5) -> Dict[str, Any]:
    """
    Query collection using text (convenience wrapper).
    Args:
        collection_name: Name of the collection
        text: Text query to embed and search
        embed_fn: Function to generate embeddings (e.g., llm_client.embed_texts)
        top_k: Number of results to return
    """
    try:
        # Generate embedding using provided function
        embeddings = embed_fn([text])
        embedding_vector = embeddings[0] if isinstance(embeddings, list) else embeddings
        
        # Query the collection
        results = query(collection_name, embedding_vector, n_results=top_k)
        
        # Flatten results for easier consumption
        return {
            "documents": results.get("documents", [[]])[0],
            "metadatas": results.get("metadatas", [[]])[0],
            "distances": results.get("distances", [[]])[0],
        }
    except Exception as e:
        logger.error(f"query_collection_by_text failed: {e}")
        raise

# -------------------------------------------------------------
# UPSERT OPERATION  
# -------------------------------------------------------------
def upsert(collection_name: str, ids: List[str], embeddings: List[List[float]], 
          documents: List[str], metadatas: Optional[List[Dict]] = None) -> Dict[str, Any]:
    """Upsert documents via HTTP API"""
    try:
        collection_id = _get_collection_id(collection_name)
        url = f"{_get_base_url()}/collections/{collection_id}/upsert"
        
        payload = {
            "ids": ids,
            "embeddings": embeddings,
            "documents": documents,
            "metadatas": metadatas or [{} for _ in ids]
        }
        
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, json=payload, headers=_get_headers())
            response.raise_for_status()
            return {"status": "ok", "count": len(ids)}
            
    except Exception as e:
        logger.error(f"Upsert failed for '{collection_name}': {e}")
        raise

# -------------------------------------------------------------
# HEALTH CHECK
# -------------------------------------------------------------
def health_check() -> Dict[str, Any]:
    """Health check via HTTP API"""
    try:
        url = f"{_get_base_url()}/collections"
        
        with httpx.Client(timeout=30.0) as client:
            response = client.get(url, headers=_get_headers())
            response.raise_for_status()
            collections = response.json()
            
            return {
                "status": "healthy",
                "collections": [c.get("name", "unknown") for c in collections]
            }
            
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "error": str(e)}