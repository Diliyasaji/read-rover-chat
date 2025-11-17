import os
import logging
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_client = None
_mode = "unknown"

def initialize_client():
    global _client, _mode

    cloud_api_key = os.getenv("CHROMA_API_KEY")
    cloud_db = os.getenv("CHROMA_DATABASE")
    cloud_tenant = os.getenv("CHROMA_TENANT")

    # --- ALWAYS USE CHROMA CLOUD CLIENT ---
    if cloud_api_key and cloud_db:
        try:
            import chromadb

            # Use CloudClient for ChromaDB 1.3.4
            _client = chromadb.CloudClient(
                api_key=cloud_api_key,
                database=cloud_db,
                tenant=cloud_tenant
            )
            _mode = "cloud"

            logger.info(f"Using ChromaDB Cloud (db={cloud_db}, tenant={cloud_tenant})")

            try:
                cols = _client.list_collections()
                logger.info(f"Connected to cloud. Found {len(cols)} collections.")
            except Exception as e:
                logger.warning(f"Cloud connection test failed: {e}")

            return _client

        except Exception as e:
            logger.exception(f"Failed to initialize ChromaDB Cloud: {e}")
            raise

    # If no cloud vars → FAIL. Never use SQLite on Azure!
    raise RuntimeError(
        "CHROMA_API_KEY and CHROMA_DATABASE not set. "
        "Local Chroma is disabled because SQLite is incompatible on Azure App Service."
    )


def get_client():
    global _client
    if _client is None:
        _client = initialize_client()
    return _client


def get_collection(name: str, reset: bool = False, metadata=None):
    client = get_client()

    if reset:
        try:
            client.delete_collection(name)
            logger.info(f"Deleted collection: {name}")
        except:
            pass

    meta = metadata or {}
    return client.get_or_create_collection(
        name=name,
        metadata=meta,
    )


def health_check():
    """Check the health of the ChromaDB connection"""
    try:
        client = get_client()
        collections = client.list_collections()
        
        collection_details = []
        for collection in collections:
            try:
                count = collection.count()
                metadata = collection.metadata
                collection_details.append({
                    "name": collection.name,
                    "count": count,
                    "metadata": metadata
                })
            except Exception as e:
                logger.warning(f"Failed to get details for collection {collection.name}: {e}")
                collection_details.append({
                    "name": collection.name,
                    "count": "error",
                    "metadata": None
                })
        
        return {
            "status": "healthy",
            "mode": _mode,
            "persist_dir": None,  # Not applicable for REST API mode
            "collections": [col.name for col in collections],
            "collection_details": collection_details
        }
        
    except Exception as e:
        logger.error(f"ChromaDB health check failed: {e}")
        return {
            "status": "unhealthy",
            "mode": _mode,
            "error": str(e)
        }
