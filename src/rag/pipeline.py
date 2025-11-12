# src/rag/pipeline.py
import os, sys
# make sure imports like `from adapters...` work when called from scripts/*
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from typing import TypedDict
from langgraph.graph import StateGraph

from adapters.vector_client import get_collection
from adapters.azure_openai import embed_texts
from openai import AzureOpenAI

client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-05-01-preview"),
)
CHAT_MODEL = os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")

class ChatState(TypedDict):
    query: str
    context: str
    answer: str

def node_retrieve(state: ChatState):
    col = get_collection("readrover-knowledge")
    qv = embed_texts([state["query"]])[0]
    res = col.query(query_embeddings=[qv], n_results=5)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    context = "\n\n".join(
        f"[{m.get('source', 'doc')}#{m.get('chunk', 0)}] {d}" for d, m in zip(docs, metas)
    )
    return {"context": context}

def node_generate(state: ChatState):
    system_prompt = "You are a helpful library assistant. Use only the provided context to answer."
    user_prompt = f"Question: {state['query']}\n\nContext:\n{state['context']}"
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
        temperature=0.4,
    )
    return {"answer": resp.choices[0].message.content}

def build_graph():
    g = StateGraph(ChatState)
    g.add_node("retrieve", node_retrieve)
    g.add_node("generate", node_generate)
    g.add_edge("retrieve", "generate")
    g.set_entry_point("retrieve")
    g.set_finish_point("generate")
    return g.compile()

graph = build_graph()

def ask(query: str) -> str:
    return graph.invoke({"query": query, "context": "", "answer": ""})["answer"]
