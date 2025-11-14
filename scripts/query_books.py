import os, sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import embed_texts


def search_books(query, k=5, collection="readrover-books", min_sim=None):
    col = get_collection(collection)
    qv = embed_texts([query])[0]

    res = col.query(query_embeddings=[qv], n_results=k)

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    hits = []
    for doc, meta, dist in zip(docs, metas, dists):
        sim = 1 - dist if dist is not None else None

        if min_sim and sim is not None and sim < min_sim:
            continue

        hits.append({
            "book_id": meta.get("book_id"),
            "title": meta.get("title"),
            "category": meta.get("category"),
            "similarity": round(sim, 4) if sim else None,
            "distance": dist,
            "text": doc[:300] + ("..." if len(doc) > 300 else "")
        })

    return hits


if __name__ == "__main__":
    rows = search_books("fantasy books", k=8)
    for r in rows:
        print("\n---")
        print(r)
