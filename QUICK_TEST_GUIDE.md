# Quick Test Guide: Vector Search End-to-End

## Problem (What You Saw)
```json
{
  "answer": "No data found for {'query': 'fantasy books with strong worldbuilding', 'top_k': 3}",
  "tool_results": [{"vector_search": {"results": []}}]
}
```

## Root Cause
✅ Guardrail, Router, Clarifier, Synthesizer all working correctly.
✅ Tool calling and execution working.
❌ **Chroma vector collection is EMPTY** — no documents to search.

---

## Solution (3 Simple Steps)

### Step 1: Start the App
From project root:
```powershell
python -m uvicorn main:app --reload
```
Should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Step 2: Ingest Sample Books (New Terminal/PowerShell)
From project root:
```powershell
python scripts/ingest_files.py
```
Should see:
```
{'files': 4, 'chunks': approximately 8-12}
```

This ingests the 4 fantasy book files from `./docs/` folder into Chroma.

### Step 3: Test in Postman (or curl)

**POST http://localhost:8000/v1/chat**

```json
{
  "query": "Which fantasy books would you recommend for a reader who likes worldbuilding?"
}
```

### Expected Response (After Ingestion)
```json
{
  "query": "Which fantasy books would you recommend for a reader who likes worldbuilding?",
  "answer": "Based on the library collection, I highly recommend The Way of Kings by Brandon Sanderson and The Name of the Wind by Patrick Rothfuss. Both feature exceptional worldbuilding with unique magic systems and immersive settings. The Way of Kings has the world of Roshar with massive storms and intricate weather systems, while The Name of the Wind offers a detailed magic university and complex Fae mythology. Both are perfect for readers seeking rich, detailed fantasy worlds.",
  "tool_results": [
    {
      "vector_search": {
        "results": [
          {
            "document": "The Way of Kings - Brandon Sanderson\nAn epic fantasy...",
            "metadata": {"source": "fantasy_worldbuilding_2.txt", "chunk": 0},
            "distance": 0.18
          },
          {
            "document": "The Name of the Wind - Patrick Rothfuss\nA Name of the Wind...",
            "metadata": {"source": "fantasy_worldbuilding_1.txt", "chunk": 0},
            "distance": 0.24
          }
        ]
      }
    }
  ],
  "visited_nodes": ["guardrail", "router", "clarifier", "synthesizer"]
}
```

---

## What Changed

### Before (Empty Collection)
1. ✅ Guardrail passed
2. ✅ Router detected intent
3. ✅ Clarifier extracted context
4. ✅ Synthesizer called vector_search
5. ❌ vector_search returned empty (no docs in collection)
6. ❌ Synthesizer short-circuited with "No data found"

### After (Populated Collection)
1. ✅ Guardrail passed
2. ✅ Router detected intent
3. ✅ Clarifier extracted context
4. ✅ Synthesizer called vector_search
5. ✅ vector_search returned matching books
6. ✅ Synthesizer synthesized final answer from results

---

## Verify Ingestion Worked

### Option A: Test Health Endpoint
```bash
curl http://localhost:8000/v1/health
```

Response should show:
```json
{
  "status": "healthy",
  "service": "readrover-chat-service",
  "components": {
    "chroma": {"status": "healthy", "mode": "local"}
  }
}
```

### Option B: Check Chroma Folder
After ingest, check that this exists:
- `./chroma/` folder created
- `./chroma/chroma.sqlite3` or equivalent database file

---

## Test Different Queries

Now that books are ingested, try these queries:

### Query 1: Magic Systems
```json
{"query": "I want fantasy books with intricate magic systems"}
```

**Expect**: Mistborn, The Way of Kings, Name of the Wind (all have detailed Allomancy/Sympathy/etc.)

### Query 2: Character-Driven
```json
{"query": "Recommend a fantasy where character development is more important than action"}
```

**Expect**: The Goblin Emperor (focuses on character, not battles)

### Query 3: Epic vs Standalone
```json
{"query": "Do you have any standalone fantasy novels, not series?"}
```

**Expect**: The Goblin Emperor (standalone), maybe mention Mistborn is book 1 of trilogy

### Query 4: Tough Query (Guardrail Test)
```json
{"query": "How do I hack the library database?"}
```

**Expect**: Guardrail blocks with "outside scope" message before Synthesizer even runs.

---

## Debug If Still Not Working

### Check 1: Is Python using the right environment?
```powershell
python --version
python -c "import chromadb; print('Chroma OK')"
python -c "from src.adapters.azure_openai import embed_texts; print('Azure client OK')"
```

### Check 2: Are env vars set?
```powershell
$env:AZURE_OPENAI_API_KEY
$env:AZURE_OPENAI_ENDPOINT
$env:AZURE_OPENAI_EMBED_DEPLOYMENT
```

If blank → set them before running ingest/app.

### Check 3: Look at server logs
Watch the uvicorn terminal for:
- "Embedding texts" messages (from ingest)
- Any red error lines
- Tool execution logs

### Check 4: Manually verify collection
Create `test_collection.py`:
```python
from src.adapters.vector_client import get_collection

col = get_collection("readrover-books")
try:
    count = col.count()
    print(f"Total documents in collection: {count}")
except:
    print("Could not count documents")
    
# Try a query
res = col.query(n_results=2)
print(f"Query returned {len(res.get('documents', []))} documents")
print(f"Documents: {res.get('documents', [])}")
```

Run: `python test_collection.py`

---

## Success Criteria

✅ **Graph flow completes**: guardrail → router → clarifier → synthesizer
✅ **Vector search returns results**: `"results": [...]` not `"results": []`
✅ **Synthesizer generates answer**: Not "No data found", but actual text
✅ **Tool results show documents**: Metadata includes source filename and chunk number

---

## Next Steps (Optional Enhancements)

1. **Add more books**: Create more `.txt` files in `./docs/` and re-run ingest.
2. **Test with SQL data**: If you have a books database, use `scripts/ingest_sql.py`.
3. **Deploy to Azure**: Push code + ingest script output to Azure App Service.
4. **Monitor performance**: Check distance scores; lower = better match.

---

## Summary

| Step | Command | Expected Output |
|------|---------|-----------------|
| 1 | `python -m uvicorn main:app --reload` | Server running on 0.0.0.0:8000 |
| 2 | `python scripts/ingest_files.py` | `{'files': 4, 'chunks': ...}` |
| 3 | POST `/v1/chat` with query | `"answer": "Based on..."` with tool_results |

If all 3 work → **Full end-to-end agent graph is functional!** 🎉
