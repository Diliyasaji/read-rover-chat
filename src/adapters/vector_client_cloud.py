"""
Cloud-only ChromaDB client to avoid SQLite dependencies in deployment.
This version uses HTTP requests directly to ChromaDB Cloud API.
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
# HTTP CLIENT
# -------------------------------------------------------------
def _get_headers():
    """Get headers for ChromaDB Cloud API"""
    return {
        "Authorization": f"Bearer {CHROMA_API_KEY}",
        "Content-Type": "application/json"
    }

def _get_base_url():
    """Get base URL for ChromaDB Cloud API"""
    return f"{CHROMA_BASE_URL}/api/v2/tenants/{CHROMA_TENANT}/databases/{CHROMA_DATABASE}"

# -------------------------------------------------------------
# COLLECTION OPERATIONS
# -------------------------------------------------------------
async def get_or_create_collection(name: str) -> Dict[str, Any]:
    """Get or create a collection via HTTP API"""
    url = f"{_get_base_url()}/collections"
    
    async with httpx.AsyncClient() as client:
        # Try to get existing collection first
        response = await client.get(url, headers=_get_headers())
        if response.status_code == 200:
            collections = response.json()
            for col in collections:
                if col.get("name") == name:
                    return col
        
        # Create new collection
        payload = {
            "name": name,
            "metadata": {"source": "readrover"}
        }
        response = await client.post(url, json=payload, headers=_get_headers())
        response.raise_for_status()
        return response.json()

def get_collection(name: str) -> str:
    """Get collection ID for sync operations"""
    import asyncio
    import threading
    
    try:
        loop = asyncio.get_running_loop()
        def run_in_thread():
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(get_or_create_collection(name))["id"]
            finally:
                new_loop.close()
        
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(run_in_thread)
            return future.result()
            
    except RuntimeError:
        return asyncio.run(get_or_create_collection(name))["id"]

# -------------------------------------------------------------
# QUERY OPERATION
# -------------------------------------------------------------
def query(collection_name: str, embedding: List[float], n_results: int = 3) -> Dict[str, Any]:
    """Query collection via HTTP API"""
    try:
        collection_id = get_collection(collection_name)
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

# -------------------------------------------------------------
# UPSERT OPERATION  
# -------------------------------------------------------------
def upsert(collection_name: str, ids: List[str], embeddings: List[List[float]], 
          documents: List[str], metadatas: Optional[List[Dict]] = None) -> Dict[str, Any]:
    """Upsert documents via HTTP API"""
    try:
        collection_id = get_collection(collection_name)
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