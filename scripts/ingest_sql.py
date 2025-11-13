#ingest_sql.py
import os, sys, math
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from adapters.vector_client import get_collection
from adapters.azure_openai import embed_texts
from adapters.sql_client import get_connection
from utils.chunker import split_words

TABLE = "dbo.Book"

def columns_in(table: str):
    conn = get_connection()
    cur = conn.cursor()
    schema, name = (table.split(".") + ["dbo"])[:2] if "." in table else ("dbo", table)
    cur.execute("""
        SELECT COLUMN_NAME
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = ? AND TABLE_NAME = ?
    """, (schema, name))
    cols = {r[0] for r in cur.fetchall()}
    conn.close()
    return cols

def pick(cols, candidates, required=True):
    for c in candidates:
        if c in cols:
            return c
    if required:
        raise RuntimeError(f"None of {candidates} found in {TABLE}. Have: {sorted(cols)}")
    return None

def fetch_books(limit=1000):
    cols = columns_in(TABLE)
    id_col      = pick(cols, ["BookId","book_id","Id","ID"])
    title_col   = pick(cols, ["Title","title","Name"])
    desc_col    = pick(cols, ["Description","description","Summary","Abstract"])
    category_col= pick(cols, ["Category","category","Genre"], required=False)
    author_col  = pick(cols, ["Author","author","Writer"], required=False)

    conn = get_connection()
    cur = conn.cursor()
    select_cols = [id_col, title_col, desc_col] + ([category_col] if category_col else []) + ([author_col] if author_col else [])
    cur.execute(f"SELECT TOP ({int(limit)}) {', '.join(select_cols)} FROM {TABLE}")
    rows = cur.fetchall()
    conn.close()
    return rows, id_col, title_col, desc_col, category_col, author_col
def ingest_books(limit=1000, collection="readrover-books", batch_size=256):
    col = get_collection(collection)
    rows, id_col, title_col, desc_col, category_col, author_col = fetch_books(limit)

    ids, docs, metas = [], [], []
    for row in rows:
        if category_col:
            book_id, title, desc, category = row
        else:
            book_id, title, desc = row
            category = None

        text = f"{(title or '').strip()}. {(desc or '').strip()}".strip(". ").strip()
        if not text:
            continue

        chunks = split_words(text, max_words=200, overlap=30)
        for i, ch in enumerate(chunks):
            ids.append(f"{book_id}:{i}")
            docs.append(ch)
            metas.append({
                "book_id": int(book_id),
                "chunk": i,
                "title": title,
                **({"category": category} if category is not None else {}),
                **({"author": author} if author is not None else {})
            })

    print(f"Fetched {len(rows)} SQL rows → {len(docs)} text chunks using columns: "
          f"{id_col}, {title_col}, {desc_col}" + (f", {category_col}" if category_col else ""))

    if not docs:
        print("No documents to embed.")
        return

    total = len(docs)
    num_batches = math.ceil(total / batch_size)
    start = 0
    for b in range(num_batches):
        end = min(start + batch_size, total)
        vecs = embed_texts(docs[start:end])
        col.upsert(
            ids=ids[start:end],
            documents=docs[start:end],
            metadatas=metas[start:end],
            embeddings=vecs,
        )
        print(f"Upserted batch {b+1}/{num_batches}: {end-start} items")
        start = end

    print(f" Inserted {total} chunks into '{collection}'")

if __name__ == "__main__":
    ingest_books(200)
