#query_test.py
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from adapters.vector_client import get_collection
from adapters.azure_openai import embed_texts

def search(query: str, k: int = 5, collection_name: str = "readrover-knowledge"):
    col = get_collection(collection_name)
    qv = embed_texts([query])[0]
    res = col.query(
    query_embeddings=[qv],
    n_results=k,
    where={"source": {"$contains": "docs"}},
)


    if not res or not res.get("documents") or not res["documents"] or not res["documents"][0]:
        return []

    hits = []
    for i, doc in enumerate(res["documents"][0]):
        hits.append({
            "id": res["ids"][0][i],
            "text": doc,
            "meta": res["metadatas"][0][i],
            "score": res.get("distances", [[None]])[0][i],
        })
    return hits

if __name__ == "__main__":
    questions = [
        "How do reservations and cancellations work in the library system?",
        "What are the main features of the ReadRover system?",
        "How does ReadRover handle notifications?",
    ]
    q = questions[2]

    results = search(q, k=3)
    if not results:
        print("No results. Did you ingest any files into 'readrover-knowledge'?")
    else:
        for h in results:
            dist = h["score"] if h["score"] is not None else 0.0
            similarity = 1.0 - dist
            print("\n---")
            print("ID   :", h["id"])
            print("Dist :", round(dist, 4), "(lower is better)")
            print("Sim  :", round(similarity, 4))
            print("Meta :", h["meta"])
            text = h["text"]
            print("Text :", (text[:400] + "...") if len(text) > 400 else text)

