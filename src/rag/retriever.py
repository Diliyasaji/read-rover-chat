from src.adapters.vector_client import get_collection
from src.rag.embedder import get_embeddings

def retrieve(query: str, k: int = 5, collection_name: str = "readrover-knowledge"):
    col = get_collection(collection_name)
    q_emb = get_embeddings([query])[0]
    res = col.query(query_embeddings=[q_emb], n_results=k)
    return [
        {
            "id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "metadata": res["metadatas"][0][i],
            "score": res.get("distances", [[None]])[0][i],
        }
        for i in range(len(res["documents"][0]))
    ]
