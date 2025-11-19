import os
import logging
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

# -------------------------------------------------------------
# LOAD CHROMA CLOUD ENV VARIABLES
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
# CREATE CLOUD CLIENT ONCE (RECOMMENDED BY CHROMA)
# -------------------------------------------------------------
try:
    client = chromadb.CloudClient(
        api_key=CHROMA_API_KEY,
        tenant=CHROMA_TENANT,
        database=CHROMA_DATABASE,
        settings=Settings(anonymized_telemetry=False)
    )
    logger.info("Chroma Cloud client initialized.")
except Exception as e:
    raise RuntimeError(f"Failed to initialize Chroma client: {e}")

# -------------------------------------------------------------
# GET OR CREATE COLLECTION
# -------------------------------------------------------------
def get_collection(name: str):
    """Retrieve or create a collection in Chroma Cloud."""
    try:
        col = client.get_or_create_collection(
            name=name,
            metadata={"source": "readrover"}
        )
        return col
    except Exception as e:
        logger.error(f"Error getting collection '{name}': {e}")
        raise

# -------------------------------------------------------------
# UPSERT
# -------------------------------------------------------------
def upsert(collection_name: str, ids, embeddings, documents, metadatas=None):
    """Insert/update vectors in Chroma Cloud."""
    try:
        col = get_collection(collection_name)
        col.upsert(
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
# QUERY
# -------------------------------------------------------------
def query(collection_name: str, embedding, n_results=3):
    """Perform vector similarity search in Chroma Cloud."""
    try:
        col = get_collection(collection_name)
        results = col.query(
            query_embeddings=[embedding],
            n_results=n_results
        )
        return results
    except Exception as e:
        logger.error(f"Query failed on collection '{collection_name}': {e}")
        raise

def query_collection_by_text(collection_name: str, text: str, embed_fn, top_k: int = 5):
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
# HEALTH CHECK
# -------------------------------------------------------------
def health_check():
    """Verify Chroma Cloud connection."""
    try:
        collections = client.list_collections()
        return {
            "status": "healthy",
            "collections": [c.name for c in collections]
        }
    except Exception as e:
        logger.error("Health check failed:", e)
        return {"status": "unhealthy", "error": str(e)}

