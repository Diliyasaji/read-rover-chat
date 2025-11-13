#query_books.py
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from adapters.vector_client import get_collection
from adapters.azure_openai import embed_texts

def search_books(query, k=5, collection="readrover-books", min_sim: float | None = None, where: dict | None = None):
    col = get_collection(collection)
    qv = embed_texts([query])[0]
    res = col.query(
        query_embeddings=[qv],
        n_results=k,
        # where=where or {},
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    hits = []
    for doc, meta, dist in zip(docs, metas, dists):
        sim = (1 - dist) if dist is not None else None
        if min_sim is not None and sim is not None and sim < min_sim:
            continue
        hits.append({
            "book_id": meta.get("book_id"),
            "title": meta.get("title"),
            "category": meta.get("category"),
            "distance": dist,
            "similarity": round(sim, 4) if sim is not None else None,
            "text": doc[:300] + ("..." if len(doc) > 300 else "")
        })
    return hits

if __name__ == "__main__":
    results = search_books("fantasy books", k=8, min_sim=None)
    if not results:
        print("No results (possibly due to strict filters or weak matches). Try removing filters, increasing k, or checking ingest.")
    else:
        seen = set()
        for r in results:
            if r["book_id"] in seen:
                continue
            seen.add(r["book_id"])

            print("\n---")
            print("Book ID :", r["book_id"])
            print("Title   :", r["title"])
            print("Category:", r["category"])
            print("Dist    :", round(r["distance"], 4), "(lower=better)")
            print("Sim     :", r["similarity"])
            print("Text    :", r["text"])
