"""
Small optional RAG helpers: ask() and ask_stream()

These helpers are ONLY for debugging or CLI usage.

Your production system uses tool-calling (vector_search + SQL tools),
so these should NOT interfere with that pipeline.

We keep these helpers simple:
- retrieve top-k docs from Chroma
- build a structured context prompt
- ask Azure GPT-4o normally (NOT tool-calling)
"""
from typing import Generator
from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import AzureOpenAIClient

llm = AzureOpenAIClient()


def _format_context(docs, metas) -> str:
    """Format retrieved docs into a readable context block."""
    if not docs:
        return "No relevant books found."

    parts = []
    for d, m in zip(docs, metas):
        title = m.get("title", "Unknown")
        chunk = m.get("chunk", 0)
        parts.append(f"[{title} :: chunk {chunk}]\n{d}")

    return "\n\n".join(parts)


def ask(query: str) -> str:
    """
    Simple NON-TOOL mode RAG query.
    Retrieves docs → constructs a context prompt → GPT-4o normal chat.
    """
    try:
        col = get_collection("readrover-books")
        qv = llm.embed_texts([query])[0]
        res = col.query(query_embeddings=[qv], n_results=5)

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]

        context = _format_context(docs, metas)

        prompt = (
            "You are a helpful library assistant.\n"
            "Only answer using the provided context. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"User Question: {query}\n\n"
            f"Context:\n{context}"
        )

        return llm.chat(prompt)

    except Exception as e:
        return f"Error: {e}"


def ask_stream(query: str) -> Generator[str, None, None]:
    """
    Limited streaming RAG helper.
    IMPORTANT: AzureOpenAIClient.chat_stream() is async,
    so this helper cannot stream token-by-token unless used inside async code.

    Here we fallback to non-stream mode for CLI use.
    """
    try:
        col = get_collection("readrover-books")
        qv = llm.embed_texts([query])[0]
        res = col.query(query_embeddings=[qv], n_results=5)

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]

        context = _format_context(docs, metas)

        prompt = (
            "You are a helpful library assistant.\n"
            "Only answer using the provided context. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"User Question: {query}\n\n"
            f"Context:\n{context}"
        )

        yield llm.chat(prompt)

    except Exception as e:
        yield f"Error: {e}"
