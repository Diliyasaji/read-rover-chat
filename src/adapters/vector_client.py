import os
import logging
from typing import Optional
from dotenv import load_dotenv
import chromadb
from chromadb import Settings

load_dotenv()

logger = logging.getLogger(__name__)

PERSIST_DIR = os.path.abspath(os.getenv("CHROMA_PERSIST_DIR", "./chroma"))

client: Optional[chromadb.PersistentClient] = None

def initialize_client():
    """Initialize the ChromaDB client with proper error handling."""
    global client
    try:
        os.makedirs(PERSIST_DIR, exist_ok=True)
        
        client = chromadb.PersistentClient(
            path=PERSIST_DIR,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        logger.info(f"ChromaDB client initialized with persist directory: {PERSIST_DIR}")
        return client
    except Exception as e:
        logger.error(f"Failed to initialize ChromaDB client: {e}")
        raise

def get_client():
    """Get the ChromaDB client, initializing if necessary."""
    global client
    if client is None:
        client = initialize_client()
    return client

def get_collection(name: str = "readrover-knowledge", reset: bool = False):
    """Get or create a collection with proper error handling."""
    try:
        client = get_client()
        if reset:
            try:
                client.delete_collection(name)
                logger.info(f"Reset collection: {name}")
            except Exception as e:
                logger.warning(f"Could not reset collection {name}: {e}")
        
        collection = client.get_or_create_collection(
            name=name,
            metadata={"description": "ReadRover knowledge base"}
        )
        logger.debug(f"Retrieved collection: {name}")
        return collection
    except Exception as e:
        logger.error(f"Failed to get collection {name}: {e}")
        raise

def health_check() -> dict:
    """Check the health of the ChromaDB connection."""
    try:
        client = get_client()
        collections = client.list_collections()
        return {
            "status": "healthy",
            "persist_dir": PERSIST_DIR,
            "collections": [col.name for col in collections]
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "persist_dir": PERSIST_DIR
        }
