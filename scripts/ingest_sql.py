<<<<<<< HEAD
import os, sys, math

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

=======
import os
import sys
import math
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
>>>>>>> d417ace10c31f474d0208a5b66a0ed4742635fc9
from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import embed_texts
from src.adapters.sql_client import SQLClient
from src.rag.utils.chunker import split_words

TABLE = "dbo.Book"


def columns_in(table: str):
    sql = SQLClient()
    conn = sql._connect()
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
    sql = SQLClient()
    cols = columns_in(TABLE)

    id_col = pick(cols, ["BookId", "book_id", "Id", "ID"])
    title_col = pick(cols, ["Title", "title", "Name"])
    desc_col = pick(cols, ["Description", "description", "Summary", "Abstract"])
    category_col = pick(cols, ["Category", "category", "Genre"], required=False)
    author_col = pick(cols, ["Author", "author", "Writer"], required=False)

    select_cols = [id_col, title_col, desc_col]
    if category_col:
        select_cols.append(category_col)
    if author_col:
        select_cols.append(author_col)

    conn = sql._connect()
    cur = conn.cursor()
    cur.execute(f"SELECT TOP ({int(limit)}) {', '.join(select_cols)} FROM {TABLE}")
    rows = cur.fetchall()
    conn.close()

    return rows, id_col, title_col, desc_col, category_col, author_col


def ingest_books(limit=1000, collection="readrover-books", batch_size=256):
    col = get_collection(collection)
    rows, id_col, title_col, desc_col, category_col, author_col = fetch_books(limit)

    ids, docs, metas = [], [], []

    for row in rows:
        book_id = row[0]
        title = row[1]
        desc = row[2]

        idx = 3
        category = row[idx] if category_col and len(row) > idx else None
        idx += 1 if category_col else 0
        author = row[idx] if author_col and len(row) > idx else None

        text_parts = [
            (title or '').strip(),
            f"by {author}" if author else "",
            (desc or '').strip()
        ]

        text = ". ".join(part for part in text_parts if part).strip(". ")
        if not text:
            continue

        chunks = split_words(text, max_words=200, overlap=30)

        for i, ch in enumerate(chunks):
            ids.append(f"{book_id}:{i}")
            docs.append(ch)

            meta = {
                "book_id": int(book_id),
                "chunk": i,
                "title": title or "Unknown Title"
            }
            if category:
                meta["category"] = category
            if author:
                meta["author"] = author

            metas.append(meta)

    if not docs:
        print("No documents to embed.")
        return

    total = len(docs)
    print(f"SQL → {len(rows)} rows → {total} chunks")

    # Batch embedding
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        vecs = embed_texts(docs[start:end])
        col.upsert(
            ids=ids[start:end],
            documents=docs[start:end],
            metadatas=metas[start:end],
            embeddings=vecs,
        )
        print(f"Batch {start}–{end} complete")

    print(f"Done → inserted {total} chunks into '{collection}'")


if __name__ == "__main__":
    ingest_books(200)
