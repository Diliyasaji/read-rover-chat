# scripts/test_search.py
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

def test_search(query: str):
    """Test document retrieval without requiring Azure OpenAI chat completion."""
    try:
        from adapters.vector_client import get_collection
        from adapters.azure_openai import embed_texts
        
        print(f"🔍 Searching for: {query}")
        print("=" * 50)
        
        # Get collection
        col = get_collection("readrover-knowledge")
        print(f"📚 Collection has {col.count()} documents")
        
        # Get query embedding
        qv = embed_texts([query])[0]
        
        # Query the collection
        res = col.query(query_embeddings=[qv], n_results=3)
        
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        distances = res.get("distances", [[]])[0]
        
        print(f"\n📝 Found {len(docs)} relevant documents:")
        
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
            print(f"\n--- Result {i+1} (similarity: {1-dist:.3f}) ---")
            print(f"Source: {meta.get('source', 'unknown')}")
            print(f"Content: {doc[:300]}...")
            
        return docs
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 Make sure Azure OpenAI environment variables are set for embeddings.")
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

if __name__ == "__main__":
    query = input("Enter search query: ") if len(sys.argv) < 2 else " ".join(sys.argv[1:])
    test_search(query)