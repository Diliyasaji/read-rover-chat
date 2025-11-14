import os
import logging
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PERSIST_DIR = os.path.abspath(os.getenv("CHROMA_PERSIST_DIR", "./chroma"))

_client: Optional[object] = None
_mode: str = "unknown"


def initialize_client():
    """Initialize Chroma client: Cloud → HTTP server → local persistent."""
    global _client, _mode
    
    cloud_api_key = os.getenv("CHROMA_API_KEY")
    cloud_tenant = os.getenv("CHROMA_TENANT")
    cloud_db = os.getenv("CHROMA_DATABASE") or os.getenv("CHROMA_DB")
    server_url = os.getenv("CHROMA_SERVER_URL")
    
    # Try cloud first to avoid SQLite issues in Azure App Service
    if cloud_api_key and cloud_db:
        try:
            import chromadb
            from chromadb import Settings
            
            kwargs = {
                "api_key": cloud_api_key,
                "database": cloud_db,
            }
            if cloud_tenant:
                kwargs["tenant"] = cloud_tenant

            _client = chromadb.CloudClient(
                **kwargs,
                settings=Settings(anonymized_telemetry=False),
            )
            _mode = "cloud"
            logger.info(
                f"Using Chroma Cloud (tenant={cloud_tenant or 'default'}, db={cloud_db})"
            )
            return _client
        except Exception as e:
            logger.error(f"Failed to connect to Chroma Cloud: {e}")
            # Don't fall back to local if cloud credentials are provided
            raise
    
    # Import chromadb here to delay the SQLite version check for non-cloud modes
    try:
        import chromadb
        from chromadb import Settings
    except RuntimeError as e:
        if "sqlite3" in str(e).lower():
            logger.error(
                f"SQLite version issue detected: {e}. "
                "Cloud mode is recommended for Azure App Service deployment."
            )
            raise RuntimeError(
                "SQLite version incompatible with this environment. "
                "Please configure CHROMA_API_KEY and CHROMA_DATABASE for cloud mode."
            )
        else:
            raise

    # Handle server mode
    try:
        if server_url:
            import chromadb
            from chromadb import Settings
            from urllib.parse import urlparse

            parsed = urlparse(server_url)
            _client = chromadb.HttpClient(
                host=parsed.hostname,
                port=parsed.port or 8000,
                ssl=parsed.scheme == "https",
                settings=Settings(anonymized_telemetry=False),
            )
            _mode = "server"
            logger.info(f"Using Chroma HTTP server at {server_url}")

        else:
            os.makedirs(PERSIST_DIR, exist_ok=True)

            # Use new PersistentClient API (ChromaDB 0.4+)
            from chromadb import PersistentClient

            _client = PersistentClient(path=PERSIST_DIR)

            _mode = "local"
            logger.info(f"Using local Chroma (PersistentClient) at {PERSIST_DIR}")

        return _client

    except Exception as e:
        logger.exception(f"Failed to initialize Chroma client: {e}")
        raise


def get_client():
    """Get the Chroma client, initializing if necessary."""
    global _client
    if _client is None:
        _client = initialize_client()
    return _client


def get_collection(name: str = "readrover-knowledge", reset: bool = False, metadata=None):
    """Get or create a collection with optional reset."""
    try:
        client = get_client()

        if reset:
            try:
                client.delete_collection(name)
                logger.info(f"Reset collection: {name}")
            except Exception as e:
                logger.warning(f"Could not reset collection {name}: {e}")

        base_meta = {"description": "ReadRover knowledge base"}
        if metadata:
            base_meta.update(metadata)

        collection = client.get_or_create_collection(
            name=name,
            metadata=base_meta,
        )
        logger.debug(f"Retrieved collection: {name}")
        return collection

    except Exception as e:
        logger.error(f"Failed to get collection {name}: {e}")
        raise


def health_check() -> dict:
    """Check the health of the Chroma connection."""
    try:
        client = get_client()
        cols = client.list_collections()
        
        # Get collection information
        collection_info = []
        for col in cols:
            try:
                collection = client.get_collection(col.name)
                count = collection.count()
                collection_info.append({
                    "name": col.name,
                    "count": count,
                    "metadata": collection.metadata
                })
            except Exception as col_e:
                collection_info.append({
                    "name": col.name,
                    "count": "error",
                    "error": str(col_e)
                })
        
        return {
            "status": "healthy",
            "mode": _mode,
            "persist_dir": PERSIST_DIR if _mode == "local" else None,
            "collections": [c.name for c in cols],
            "collection_details": collection_info,
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "mode": _mode,
            "error": str(e),
            "persist_dir": PERSIST_DIR if _mode == "local" else None,
        }
