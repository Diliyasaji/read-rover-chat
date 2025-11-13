#debug_chroma.py
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from adapters.vector_client import get_collection, health_check
from adapters.azure_openai import embed_texts

COLL = "readrover-knowledge"

# Check health first
health = health_check()
print("ChromaDB Health:", health)

col = get_collection(COLL)
print("Collection:", COLL)
try:
    print("Count:", col.count())
except Exception as e:
    print("Count failed:", e)

if col.count() == 0:
    print("Empty collection. Inserting a tiny sample...")
    doc = "ReadRover sends email reminders for reservations, due dates, and overdue returns."
    emb = embed_texts([doc])
    col.upsert(ids=["seed-1"], documents=[doc], embeddings=emb, metadatas=[{"source":"seed"}])
    print("New Count:", col.count())

qv = embed_texts(["How does ReadRover handle notifications?"])[0]
res = col.query(query_embeddings=[qv], n_results=3)
print("Query docs:", res.get("documents"))
