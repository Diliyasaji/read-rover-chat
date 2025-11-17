# Vector Search Empty Results — Diagnostics & Fix

## Problem Summary
The unified agent graph (guardrail → router → clarifier → synthesizer) is working perfectly, but `vector_search` tool returns empty results:
```json
{
  "query": "Which fantasy books would you recommend...",
  "answer": "No data found for {'query': '...', 'top_k': 3}",
  "tool_results": [{"vector_search": {"results": []}}],
  "visited_nodes": ["guardrail", "router", "clarifier", "synthesizer"]
}
```

**Root Cause**: The Chroma collection `readrover-books` is empty. No documents have been ingested yet.

---

## Solution: Ingest Documents into Vector Database

### Step 1: Prepare Documents
Create a `./docs` folder in the project root and add your book catalog files:

```
read-rover-chat-service/
├── docs/
│   ├── fantasy_books.txt
│   ├── sci_fi_collection.txt
│   ├── mystery_novels.txt
│   └── book_metadata.md
├── scripts/
│   └── ingest_files.py
└── ...
```

**Sample file content** (`docs/fantasy_books.txt`):
```
The Name of the Wind - Patrick Rothfuss
A Name of the Wind is a fantasy novel that introduces Kvothe, a legendary figure telling his own story.
The world features a magical university, detailed magic systems, and rich worldbuilding.
Readers who enjoy this book often like: The Way of Kings, Mistborn, The Goblin Emperor.

The Way of Kings - Brandon Sanderson
An epic fantasy with multiple POV characters, complex magic systems, and intricate plots.
Set in the world of Roshar with unique weather patterns, creatures, and politics.
Themes: honor, leadership, redemption. Similar to: Name of the Wind, Priory of the Orange Tree.

The Goblin Emperor - Katherine Addison
A standalone fantasy about an orc who becomes emperor through unexpected circumstances.
Focuses on court intrigue, found family, and character-driven storytelling over magic systems.
Ideal for readers seeking: cozy fantasy, diverse characters, political intrigue.
```

### Step 2: Set Up Environment Variables
Ensure your `.env` file has:
```env
AZURE_OPENAI_API_KEY=<your-key>
AZURE_OPENAI_ENDPOINT=<your-endpoint>
AZURE_OPENAI_EMBED_DEPLOYMENT=<your-embedding-model>
CHROMA_PERSIST_DIR=./chroma
```

### Step 3: Run the Ingest Script
From the project root:

```bash
# Using Python directly
python scripts/ingest_files.py

# Or with poetry/venv activated
python -m scripts.ingest_files
```

**Expected output**:
```
{'files': 3, 'chunks': 15}
```
This means 3 files were processed into ~15 document chunks (based on word boundaries).

### Step 4: Verify Ingestion
The Chroma database will persist at `./chroma/` (or configured `CHROMA_PERSIST_DIR`).

To verify:
- **Chroma file exists**: Check `./chroma/chroma.sqlite3` or directory structure.
- **Health endpoint**: GET `/v1/health` should show Chroma as healthy.

---

## Why `vector_search` Returned Empty

The flow is **100% correct**:

1. **Guardrail** ✅ passes query ("fantasy books with worldbuilding")
2. **Router** ✅ classifies intent (e.g., "book_recommendation")
3. **Clarifier** ✅ extracts context (detected_intent, title, reader_id)
4. **Synthesizer** ✅ calls `vector_search` tool with query
5. **Tool execution** ✅ runs successfully
6. **Chroma query** ✅ works, but **no documents exist**
7. **Result** → empty array `[]` → Synthesizer returns "No data found"

The Synthesizer correctly identifies empty results via `_is_empty()` check:
```python
if tool_name == "vector_search":
    return len(out.get("results", [])) == 0  # Empty = True
```

And short-circuits with a final answer rather than looping.

---

## Testing the End-to-End Flow (Post-Ingestion)

### After ingesting documents, test in Postman:

**POST /v1/chat**
```json
{
  "query": "Which fantasy books would you recommend for a reader who likes worldbuilding?"
}
```

**Expected response** (after ingestion):
```json
{
  "query": "Which fantasy books would you recommend for a reader who likes worldbuilding?",
  "answer": "Based on the knowledge base, I recommend The Way of Kings by Brandon Sanderson and The Name of the Wind by Patrick Rothfuss. Both feature intricate worldbuilding, complex magic systems, and immersive settings. Sanderson's Roshar world has unique weather and creatures, while Rothfuss's magic university system is highly detailed. Both are excellent for readers seeking deep, richly-built fantasy worlds.",
  "tool_results": [
    {
      "vector_search": {
        "results": [
          {
            "document": "The Way of Kings - Brandon Sanderson\nAn epic fantasy with multiple POV characters...",
            "metadata": {"source": "fantasy_books.txt", "chunk": 1},
            "distance": 0.25
          },
          {
            "document": "The Name of the Wind - Patrick Rothfuss\nA Name of the Wind is a fantasy novel...",
            "metadata": {"source": "fantasy_books.txt", "chunk": 0},
            "distance": 0.31
          }
        ]
      }
    }
  ],
  "visited_nodes": ["guardrail", "router", "clarifier", "synthesizer"]
}
```

---

## Debugging If Still No Results

If after ingestion you **still see empty results**, check:

### 1. **Is Chroma collection actually populated?**
Add a quick test script (`test_chroma.py`):
```python
from src.adapters.vector_client import get_collection

col = get_collection("readrover-books")
collections = col._client.list_collections()
print("Collections:", collections)

# Check if readrover-books has documents
try:
    count = col.count()
    print(f"Document count in readrover-books: {count}")
except:
    print("Could not get count")
```

Run: `python test_chroma.py`

### 2. **Is embedding working?**
```python
from src.adapters.azure_openai import embed_texts

text = "fantasy books with worldbuilding"
vec = embed_texts([text])
print(f"Embedding generated: {len(vec[0])} dimensions")
print(f"First 5 values: {vec[0][:5]}")
```

If this fails → Azure credentials issue.

### 3. **Are embeddings in Chroma?**
```python
from src.adapters.vector_client import get_collection

col = get_collection("readrover-books")

# Try direct query with dummy embedding (should fail gracefully or return something)
res = col.query(n_results=5)  # No query embedding, should still list docs
print(f"Total docs in collection: {len(res.get('documents', []))}")
```

### 4. **Check logs for errors**
Look at server logs (uvicorn terminal output) for exceptions during:
- `embed_texts()` call
- Chroma query
- Vector distance calculations

---

## Advanced: Using Pre-Built Book Metadata

If you have a structured book database, create an ingest script that:

```python
# scripts/ingest_sql_to_vector.py
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.adapters.sql_client import SQLClient
from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import embed_texts

sql = SQLClient()

# Fetch all books from SQL
books = sql.execute_query(
    "SELECT BookID, Title, Author, Description FROM Books"
)

collection = get_collection("readrover-books")
ids, docs, meta = [], [], []

for book_id, title, author, desc in books:
    doc_text = f"{title} by {author}\n\n{desc}"
    ids.append(f"book_{book_id}")
    docs.append(doc_text)
    meta.append({"source": "sql_books", "book_id": book_id, "title": title})

if docs:
    vecs = embed_texts(docs)
    collection.upsert(ids=ids, documents=docs, metadatas=meta, embeddings=vecs)
    print(f"Ingested {len(docs)} books from SQL")
```

---

## Summary

| Item | Status | Action |
|------|--------|--------|
| Guardrail node | ✅ Working | None |
| Router node | ✅ Working | None |
| Clarifier node | ✅ Working | None |
| Synthesizer node | ✅ Working | None |
| Tool calling | ✅ Working | None |
| Vector search tool | ✅ Implemented | **Ingest documents** |
| Chroma collection | ❌ Empty | **Run `ingest_files.py`** |

**Next step**: Place your book documents in `./docs/`, run the ingest script, then re-test in Postman. The full graph should then produce meaningful answers.

---

## Files Reference
- **Ingest script**: `scripts/ingest_files.py`
- **Vector client**: `src/adapters/vector_client.py`
- **Tools**: `src/adapters/tools.py`
- **Synthesizer**: `src/agents/nodes/synthesizer.py`
