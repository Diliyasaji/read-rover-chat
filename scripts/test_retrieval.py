# scripts/test_retrieval.py
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from adapters.vector_client import get_collection
from adapters.azure_openai import embed_texts

def test_retrieval(query: str):
    try:
        print(f"Query: {query}")
        print("=" * 50)
        
        # Get collection
        col = get_collection("readrover-knowledge")
        print(f"Collection count: {col.count()}")
        
        # Get query embedding
        print("Getting embeddings...")
        qv = embed_texts([query])[0]
        print(f"Embedding dimension: {len(qv)}")
        
        # Query the collection
        print("Querying collection...")
        res = col.query(query_embeddings=[qv], n_results=3)
        
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0] 
        distances = res.get("distances", [[]])[0]
        
        print(f"\nFound {len(docs)} results:")
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
            print(f"\n--- Result {i+1} (distance: {dist:.4f}) ---")
            print(f"Source: {meta.get('source', 'unknown')}")
            print(f"Content: {doc[:200]}...")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_retrieval("What is ReadRover?")