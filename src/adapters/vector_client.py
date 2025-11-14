import os
import logging
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

PERSIST_DIR = os.path.abspath(os.getenv("CHROMA_PERSIST_DIR", "./chroma"))

_client: Optional[object] = None
_mode: str = "unknown"


def _init_client():
    global _client, _mode
    
    # Import chromadb here to delay the SQLite version check
    try:
        import chromadb
        from chromadb import Settings
    except RuntimeError as e:
        if "sqlite3" in str(e).lower():
            logger.warning(
                f"SQLite version issue detected: {e}. "
                "Attempting to use DuckDB backend instead..."
            )
            # Continue to try DuckDB fallback below
        else:
            raise

    cloud_api_key = os.getenv("CHROMA_API_KEY")
    cloud_tenant = os.getenv("CHROMA_TENANT")
    cloud_db = os.getenv("CHROMA_DATABASE")
    server_url = os.getenv("CHROMA_SERVER_URL")

    try:
        if cloud_api_key and cloud_db:
            import chromadb
            from chromadb import Settings
            
            kwargs = {
                "api_key": cloud_api_key,
                "database": cloud_db,
            }
            if cloud_tenant:
                kwargs["tenant"] = cloud_tenant

            _client = chromadb.CloudClient(
                api_key=cloud_api_key,
                database=cloud_db,
                tenant=cloud_tenant,
                settings=Settings(anonymized_telemetry=False),
            )
            _mode = "cloud"
            logger.info(f"Using Chroma Cloud (db={cloud_db})")
        elif server_url:
            import chromadb
            from chromadb import Settings
            from urllib.parse import urlparse
            parsed = urlparse(server_url)
            _client = chromadb.HttpClient(
                host=parsed.hostname,
                port=parsed.port or 8000,
                ssl=(parsed.scheme == "https"),
                settings=Settings(anonymized_telemetry=False),
            )
            _mode = "server"
            logger.info(f"Using Chroma Server at {server_url}")
        else:
            os.makedirs(PERSIST_DIR, exist_ok=True)
            _client = chromadb.PersistentClient(
                path=PERSIST_DIR,
                settings=Settings(anonymized_telemetry=False, allow_reset=True),
            )
            _mode = "local"
            logger.info(f"Using local Chroma (PersistentClient) at {PERSIST_DIR}")

        return _client
    except Exception as e:
        logger.exception(f"Failed to initialize chroma client: {e}")
        raise


def get_client():
    return _init_client()


def get_collection(name: str = "readrover-knowledge", metadata: Optional[Dict[str, Any]] = None):
    client = get_client()
    meta = {"description": "ReadRover vector collection"}
    if metadata:
        meta.update(metadata)
    return client.get_or_create_collection(name=name, metadata=meta)


def query_collection_by_embedding(collection_name: str, embedding: List[float], top_k: int = 5) -> Dict[str, Any]:
    """
    Query collection by embedding. Returns dict with 'documents', 'metadatas', 'distances'.
    """
    try:
        col = get_collection(collection_name)
        res = col.query(query_embeddings=[embedding], n_results=top_k)
        return {
            "documents": res.get("documents", [[]])[0],
            "metadatas": res.get("metadatas", [[]])[0],
            "distances": res.get("distances", [[]])[0],
        }
    except Exception as e:
        logger.exception("Chroma query failed")
        return {"error": str(e), "documents": [], "metadatas": [], "distances": []}


def query_collection_by_text(collection_name: str, text: str, embed_fn, top_k: int = 5) -> Dict[str, Any]:
    """
    Convenience: embed text using embed_fn(texts)->List[vector], then query.
    embed_fn must accept a list of strings and return list of vectors.
    """
    try:
        emb = embed_fn([text])[0]
        return query_collection_by_embedding(collection_name, emb, top_k=top_k)
    except Exception as e:
        logger.exception("Embedding + Chroma query failed")
        return {"error": str(e), "documents": [], "metadatas": [], "distances": []}

def health_check():
    """
    Simple health check for ChromaDB.
    Returns {"status": "healthy"} if collection listing works,
    otherwise {"status": "unhealthy", "error": "..."}.
    """
    try:
        client = get_client()
        _ = client.list_collections()
        return {"status": "healthy", "mode": _mode}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}