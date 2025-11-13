import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import chromadb
from dotenv import load_dotenv

load_dotenv()

def migrate_to_server():
    """Migrate data from local ChromaDB to server."""
    
    local_path = os.path.abspath("./chroma")
    print(f" Reading from local ChromaDB: {local_path}")
    
    if not os.path.exists(local_path):
        print(" Local ChromaDB directory not found!")
        return
    
    local_client = chromadb.PersistentClient(path=local_path)
    
    server_host = os.getenv("CHROMA_HOST", "localhost")
    server_port = int(os.getenv("CHROMA_PORT", "8001"))
    
    print(f" Connecting to ChromaDB server: {server_host}:{server_port}")
    
    try:
        server_client = chromadb.HttpClient(host=server_host, port=server_port)
        server_client.heartbeat()
        print(" Server connection successful")
    except Exception as e:
        print(f" Cannot connect to ChromaDB server: {e}")
        print(" Make sure ChromaDB server is running:")
        print("   docker-compose up chromadb -d")
        return
    
    try:
        local_collections = local_client.list_collections()
        print(f" Found {len(local_collections)} collections to migrate")
    except Exception as e:
        print(f" Error reading local collections: {e}")
        return
    
    for local_col in local_collections:
        collection_name = local_col.name
        print(f"\n Migrating collection: {collection_name}")
        
        try:
            result = local_col.get(include=["documents", "metadatas", "embeddings"])
            doc_count = len(result['ids']) if result['ids'] else 0
            print(f" Found {doc_count} documents")
            
            if doc_count == 0:
                print("  Empty collection, skipping")
                continue
            
            server_col = server_client.get_or_create_collection(collection_name)
            
            try:
                existing = server_col.get()
                if existing['ids']:
                    print(f"   Clearing {len(existing['ids'])} existing documents")
                    server_col.delete(ids=existing['ids'])
            except:
                pass
            
            batch_size = 100
            for i in range(0, doc_count, batch_size):
                end_idx = min(i + batch_size, doc_count)
                batch_ids = result['ids'][i:end_idx]
                batch_docs = result['documents'][i:end_idx] if result.get('documents') is not None else None
                batch_metas = result['metadatas'][i:end_idx] if result.get('metadatas') is not None else None
                batch_embs = result['embeddings'][i:end_idx] if result.get('embeddings') is not None else None
                
                add_kwargs = {'ids': batch_ids}
                if batch_docs:
                    add_kwargs['documents'] = batch_docs
                if batch_metas:
                    add_kwargs['metadatas'] = batch_metas
                if batch_embs:
                    add_kwargs['embeddings'] = batch_embs
                
                server_col.add(**add_kwargs)
                print(f"  Migrated batch {i//batch_size + 1}/{(doc_count-1)//batch_size + 1}")
            
            server_count = server_col.count()
            print(f" Migration complete! Server now has {server_count} documents")
            
        except Exception as e:
            print(f" Error migrating collection {collection_name}: {e}")
            continue
    
    print(f"\n Migration completed!")
    print(f" Update your .env file:")
    print(f"   CHROMA_SERVER_URL=http://{server_host}:{server_port}")

def test_server_connection():
    """Test connection to ChromaDB server."""
    server_host = os.getenv("CHROMA_HOST", "localhost")
    server_port = int(os.getenv("CHROMA_PORT", "8001"))
    
    try:
        client = chromadb.HttpClient(host=server_host, port=server_port)
        client.heartbeat()
        collections = client.list_collections()
        print(f" Server is running with {len(collections)} collections")
        for col in collections:
            count = col.count()
            print(f"   - {col.name}: {count} documents")
        return True
    except Exception as e:
        print(f" Server connection failed: {e}")
        return False

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Test server connection only")
    args = parser.parse_args()
    
    if args.test:
        test_server_connection()
    else:
        migrate_to_server()