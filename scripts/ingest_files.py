import os, sys, glob, uuid

# Ensure src is importable
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import embed_texts
from src.rag.utils.chunker import split_words


def read_txt(p):
    return open(p, "r", encoding="utf-8").read()


<<<<<<< HEAD
=======
def read_txt(p):  
    return open(p,"r",encoding="utf-8").read()
>>>>>>> d417ace10c31f474d0208a5b66a0ed4742635fc9
def read_docx(p):
    from docx import Document
    return "\n".join([x.text for x in Document(p).paragraphs if x.text])


def load_file(p):
    ext = os.path.splitext(p)[1].lower()
    if ext in [".txt", ".md", ".log"]:
        return read_txt(p)
    if ext == ".docx":
        return read_docx(p)
    return None


def ingest_folder(folder="./docs", collection="readrover-knowledge"):
    col = get_collection(collection)

    paths = [
        p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
        if os.path.isfile(p) and os.path.splitext(p)[1].lower() in (".txt", ".md", ".log", ".docx")
    ]

    all_ids, all_docs, all_meta = [], [], []

    for p in paths:
        txt = load_file(p)
        if not txt:
            continue

        chunks = split_words(txt, max_words=550, overlap=60)
        base = os.path.basename(p) + "::" + str(uuid.uuid4())[:8]

        for i, ch in enumerate(chunks):
            all_ids.append(f"{base}:{i}")
            all_docs.append(ch)
            all_meta.append({"source": os.path.relpath(p), "chunk": i})

    if not all_docs:
        return {"files": 0, "chunks": 0}

    vecs = embed_texts(all_docs)
    col.upsert(ids=all_ids, documents=all_docs, metadatas=all_meta, embeddings=vecs)

    return {"files": len(paths), "chunks": len(all_docs)}


if __name__ == "__main__":
    print(ingest_folder("./docs"))
