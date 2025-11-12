import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from adapters.vector_client import get_collection  

col = get_collection("smoke-test")

col.upsert(
    ids=["doc1", "doc2"],
    documents=[
        "Paris is the capital of France.",
        "Delhi is the capital of India."
    ],
    embeddings=[[0.1, 0.2, 0.3], [0.11, 0.19, 0.31]]
)

res = col.query(query_embeddings=[[0.1, 0.2, 0.29]], n_results=2)
print("IDs   :", res["ids"][0])
print("Docs  :", res["documents"][0])
print("Meta  :", res["metadatas"][0])
