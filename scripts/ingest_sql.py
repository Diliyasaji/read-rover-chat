import os
import sys
import math

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from src.adapters.vector_client import get_collection, upsert
from src.adapters.azure_openai import embed_texts
from src.adapters.sql_client import get_connection
from src.utils.chunker import split_words

TABLE = "dbo.Book"


def columns_in(table: str):
    conn = get_connection()
    cur = conn.cursor()

    schema, name = ("dbo", table)
    if "." in table:
        schema, name = table.split(".")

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
        raise RuntimeError(f"None of {candidates} found. Columns: {sorted(cols)}")
    return None


def fetch_books(limit=500):
    cols = columns_in(TABLE)

    id_col = pick(cols, ["BookId", "Id", "ID"])
    title_col = pick(cols, ["Title", "Name"])
    desc_col = pick(cols, ["Description", "Summary"])
    category_col = pick(cols, ["Category", "Genre"], required=False)
    author_col = pick(cols, ["Author", "Writer"], required=False)

    conn = get_connection()
    cur = conn.cursor()

    selected = [id_col, title_col, desc_col]
    if category_col:
        selected.append(category_col)
    if author_col:
        selected.append(author_col)

    cur.execute(f"SELECT TOP ({limit}) {', '.join(selected)} FROM {TABLE}")
    rows = cur.fetchall()
    conn.close()

    return rows, id_col, title_col, desc_col, category_col, author_col


def ingest_books(limit=600, collection="readrover-books", batch_size=128):
    collection = get_collection(collection)

    rows, id_col, title_col, desc_col, category_col, author_col = fetch_books(limit)

    ids, docs, metas = [], [], []

    for row in rows:
        book_id = row[0]
        title = row[1]
        desc = row[2]

        idx = 3
        category = row[idx] if category_col else None
        idx += 1 if category_col else 0

        author = row[idx] if author_col else None

        text = ". ".join(filter(None, [
            title,
            f"by {author}" if author else "",
            desc
        ])).strip(". ")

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
                "category": category,
                "author": author
            })

    print(f"Embedding {len(docs)} chunks...")

    total = len(docs)
    batches = math.ceil(total / batch_size)

    start = 0
    for b in range(batches):
        end = min(start + batch_size, total)

        embeddings = embed_texts(docs[start:end])

        upsert(
            collection,
            ids[start:end],
            embeddings,
            docs[start:end],
            metas[start:end]
        )

        print(f"Batch {b+1}/{batches}: inserted {end-start} chunks")
        start = end

    print(f"✔ Completed ingestion: {total} chunks inserted into '{collection}'")


if __name__ == "__main__":
    ingest_books(400)
