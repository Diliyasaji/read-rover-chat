import os
from typing import TypedDict
from langgraph.graph import StateGraph

from src.adapters.vector_client_deployment import get_collection, query as chroma_query
from src.adapters.azure_openai import (
    get_client, get_main_model, embed_texts, check_guardrail
)
from src.core.logger import get_logger
from src.core.chat_session import session_manager

logger = get_logger(__name__)

DEBUG_RAG = os.environ.get("DEBUG_RAG", "false").lower() == "true"
def debug_print(*args, **kwargs):
    if DEBUG_RAG:
        print("[DEBUG]", *args, **kwargs)


# ---------------------------------------------
# STATE MODEL
# ---------------------------------------------
class ChatState(TypedDict):
    query: str
    context: str
    answer: str
    guardrail_passed: bool
    guardrail_reason: str
    chat_history: list
    retry_count: int

def node_guardrail(state: ChatState):
    try:
        chat_history = state.get("chat_history", [])
        result = check_guardrail(state["query"], chat_history)

        if not result["passed"]:
            return {
                "guardrail_passed": False,
                "guardrail_reason": result["reason"],
                "answer": (
                    f"I apologize, but I cannot process this request. "
                    f"Reason: {result['reason']}"
                )
            }

        return {
            "guardrail_passed": True,
            "guardrail_reason": result["reason"]
        }

    except Exception as e:
        logger.error(f"Guardrail error: {e}")
        return {
            "guardrail_passed": True,
            "guardrail_reason": f"Guardrail error: {e}"
        }

def node_retrieve(state: ChatState):
    if not state["guardrail_passed"]:
        return {}

    try:
        # Create embedding
        qv = embed_texts([state["query"]])[0]

        # Default
        books_res = {"documents": [[]], "metadatas": [[]]}
        docs_res = {"documents": [[]], "metadatas": [[]]}

        # Books
        try:
            books_res = chroma_query("readrover-books", qv, n_results=3)
        except Exception as e:
            logger.warning(f"Book vector query failed: {e}")

        # Documentation
        try:
            docs_res = chroma_query("readrover-knowledge", qv, n_results=3)
        except Exception as e:
            logger.warning(f"Knowledge query failed: {e}")

        # Format Books
        books_section = ""
        b_docs = books_res.get("documents", [[]])[0]
        b_meta = books_res.get("metadatas", [[]])[0]

        if b_docs:
            books_section = "### Books ###\n" + "\n\n".join(
                f"[Book: {m.get('title','Unknown')}] {d}"
                for d, m in zip(b_docs, b_meta)
            )

        # Format Docs
        docs_section = ""
        d_docs = docs_res.get("documents", [[]])[0]
        d_meta = docs_res.get("metadatas", [[]])[0]

        if d_docs:
            docs_section = "### Documentation ###\n" + "\n\n".join(
                f"[Doc: {m.get('source','doc')}#{m.get('chunk',0)}] {d}"
                for d, m in zip(d_docs, d_meta)
            )

        # Merge
        if not books_section and not docs_section:
            return {"context": "DATABASE STATUS: No matching records found."}

        final_context = "DATABASE STATUS: OK\n\n"
        if books_section:
            final_context += books_section + "\n\n"
        if docs_section:
            final_context += docs_section

        return {"context": final_context}

    except Exception as e:
        logger.error(f"Retrieve error: {e}")
        return {
            "context": f"DATABASE STATUS: Retrieval failed ({e})"
        }

def node_generate(state: ChatState):
    if not state["guardrail_passed"]:
        return {}

    system_prompt = """
You are ReadRover, a library assistant with access to a specific book database.

RULES:
1. Recommend ONLY books that appear inside the context.
2. If no books are found → say exactly:
   "I don't have any books in my database that match your request."
3. NEVER invent or hallucinate books.
4. Use conversation history when helpful.
"""

    user_prompt = f"User question: {state['query']}\n\nContext:\n{state['context']}"

    client = get_client()
    resp = client.chat.completions.create(
        model=get_main_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            *state["chat_history"],
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.4,
    )

    answer = resp.choices[0].message.content
    return {"answer": answer}


def build_graph():
    g = StateGraph(ChatState)

    g.add_node("guardrail", node_guardrail)
    g.add_node("retrieve", node_retrieve)
    g.add_node("generate", node_generate)

    g.add_edge("guardrail", "retrieve")
    g.add_edge("retrieve", "generate")

    g.set_entry_point("guardrail")
    g.set_finish_point("generate")

    return g.compile()


graph = build_graph()

def ask(query: str):
    """Non-stream version."""
    result = graph.invoke({
        "query": query,
        "context": "",
        "answer": "",
        "guardrail_passed": True,
        "guardrail_reason": "",
        "chat_history": []
    })
    return result["answer"]

def ask_stream(query: str, session_id: str):
    """Streamed response for WebSocket."""
    session = session_manager.get_or_create_session(session_id)
    chat_history = session.get_history_for_llm()

    # Guardrail
    gr = check_guardrail(query, chat_history)
    if not gr["passed"]:
        yield f"I apologize, but I cannot process this request. Reason: {gr['reason']}"
        return

    # Retrieve context
    try:
        qv = embed_texts([query])[0]
        books = chroma_query("readrover-books", qv, 3)
        docs = chroma_query("readrover-knowledge", qv, 3)
    except:
        books, docs = {}, {}

    # Build context
    context = ""
    try:
        b_docs = books.get("documents", [[]])[0]
        b_meta = books.get("metadatas", [[]])[0]
        if b_docs:
            context += "### Books ###\n" + "\n\n".join(
                f"[Book: {m.get('title')}] {d}"
                for d, m in zip(b_docs, b_meta)
            ) + "\n\n"
    except:
        pass

    try:
        d_docs = docs.get("documents", [[]])[0]
        d_meta = docs.get("metadatas", [[]])[0]
        if d_docs:
            context += "### Documentation ###\n" + "\n\n".join(
                f"[Doc: {m.get('source','doc')}#{m.get('chunk',0)}] {d}"
                for d, m in zip(d_docs, d_meta)
            )
    except:
        pass

    if not context.strip():
        context = "DATABASE STATUS: No results found."

    # Build prompt
    system_prompt = """
You are ReadRover, a library assistant.
Follow the rules:
- Only recommend books appearing inside the context.
- If no books appear, say: "I don't have any books in my database that match your request."
"""
    full_prompt = f"User question: {query}\n\nContext:\n{context}"

    # Stream response
    client = get_client()
    stream = client.chat.completions.create(
        model=get_main_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            *chat_history,
            {"role": "user", "content": full_prompt}
        ],
        stream=True,
        temperature=0.4
    )

    final_answer = ""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            piece = chunk.choices[0].delta.content
            final_answer += piece
            yield piece

    # Save to history
    session.add_message("user", query)
    session.add_message("assistant", final_answer)


def get_chat_history(session_id: str) -> list:
    """Get chat history for a given session ID"""
    session = session_manager.get_or_create_session(session_id)
    return session.get_history_for_llm()
