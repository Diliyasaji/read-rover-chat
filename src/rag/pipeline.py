# src/rag/pipeline.py

import os
import sys
import logging
from typing import TypedDict, List, Dict, Any, Optional

# Make sure imports work even when called from /scripts
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from langgraph.graph import StateGraph
from adapters.vector_client import VectorClient
from adapters.azure_openai import AzureOpenAIClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# COLLECTION (FINAL & CORRECT)
# ---------------------------------------------------------
KNOWLEDGE_COLLECTION = "readrover-knowledge"


# =====================================================================
# 1) MINIMAL PIPELINE CLASS (to satisfy chat_route import)
# =====================================================================
class Pipeline:
    """
    Kept only for backward compatibility.
    SearchNode will still call this.
    Internally it calls the same retrieval logic as LangGraph.
    """

    def __init__(
        self,
        sql_client=None,
        vector_client=None,
        azure_client=None,
    ):
        self.vector = vector_client or VectorClient()
        self.llm = azure_client or AzureOpenAIClient()

    def _embed(self, text: str) -> List[float]:
        return self.llm.embed_texts([text])[0]

    def _format_results(self, res: Dict[str, Any]):
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        ids = res.get("ids", [[]])[0]

        output = []
        for i, d in enumerate(docs):
            output.append({
                "id": ids[i] if i < len(ids) else None,
                "text": d,
                "metadata": metas[i] if i < len(metas) else {},
                "distance": float(dists[i]) if i < len(dists) else None,
            })
        return output

    def search(
        self,
        query: Optional[str] = None,
        title: Optional[str] = None,
        author: Optional[str] = None,
        category: Optional[str] = None,
        top_k: int = 5,
    ):
        """Main search used by SearchNode."""
        q = query or title or author or category or ""
        if not q.strip():
            return []

        try:
            emb = self._embed(q)
            col = self.vector.get_collection(KNOWLEDGE_COLLECTION)
            res = col.query(query_embeddings=[emb], n_results=top_k)
            return self._format_results(res)
        except Exception as e:
            logger.exception("Pipeline.search failed: %s", e)
            return []


# =====================================================================
# 2) LANGGRAPH RAG LOGIC
# =====================================================================

class ChatState(TypedDict):
    query: str
    context: str
    answer: str


def node_retrieve(state: ChatState):
    """Retrieve top-K docs from readrover-knowledge."""

    query = state["query"]
    if not query.strip():
        return {"context": ""}

    vector = VectorClient()
    col = vector.get_collection(KNOWLEDGE_COLLECTION)

    llm = AzureOpenAIClient()
    qv = llm.embed_texts([query])[0]

    try:
        res = col.query(query_embeddings=[qv], n_results=5)
    except Exception as e:
        logger.exception("RAG retrieve failed: %s", e)
        return {"context": ""}

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]

    context_parts = []
    for doc, meta in zip(docs, metas):
        src = meta.get("source", "doc")
        chunk = meta.get("chunk", 0)
        context_parts.append(f"[{src}#{chunk}] {doc}")

    context = "\n\n".join(context_parts)
    return {"context": context}


def node_generate(state: ChatState):
    """Generate answer given retrieved context."""

    llm = AzureOpenAIClient()

    system_prompt = (
        "You are a helpful library assistant. "
        "Use only the provided context. "
        "If the context is insufficient, say you are not sure."
    )

    user_prompt = f"Question:\n{state['query']}\n\nContext:\n{state['context']}"

    try:
        resp = llm.client.chat.completions.create(
            model=llm.chat_deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=250,
        )
        answer = resp.choices[0].message["content"]
        return {"answer": answer}

    except Exception as e:
        logger.exception("RAG generation failed: %s", e)
        return {"answer": "Sorry, I couldn't generate an answer."}


def build_graph():
    g = StateGraph(ChatState)

    g.add_node("retrieve", node_retrieve)
    g.add_node("generate", node_generate)

    g.add_edge("retrieve", "generate")

    g.set_entry_point("retrieve")
    g.set_finish_point("generate")

    return g.compile()


graph = build_graph()


# =====================================================================
# PUBLIC CALL (STANDALONE RAG)
# =====================================================================
def ask(query: str) -> str:
    """Run RAG independently."""
    result = graph.invoke({"query": query, "context": "", "answer": ""})
    return result["answer"]
