import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# Enable debug logging by setting environment variable: DEBUG_RAG=true
DEBUG_RAG = os.environ.get("DEBUG_RAG", "false").lower() == "true"

def debug_print(*args, **kwargs):
    """Print debug information only if DEBUG_RAG is enabled"""
    if DEBUG_RAG:
        print("[DEBUG]", *args, **kwargs)

from typing import TypedDict
from langgraph.graph import StateGraph

from adapters.vector_client import get_collection
from adapters.azure_openai import embed_texts, check_guardrail, get_client, get_main_model, GuardrailException

client = get_client()
CHAT_MODEL = get_main_model()
from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import get_azure_client
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)
azure_client = get_azure_client()

class ChatState(TypedDict):
    query: str
    context: str
    answer: str
    guardrail_passed: bool
    guardrail_reason: str

def node_guardrail(state: ChatState):
    """First gate: Check query with GPT-4o-mini guardrail"""
    try:
        result = check_guardrail(state["query"])
        
        if not result["passed"]:
            # Query blocked by guardrail
            print(f"Query blocked: {result['reason']}")
            return {
                "guardrail_passed": False,
                "guardrail_reason": result["reason"],
                "answer": f"I apologize, but I cannot process this request. Reason: {result['reason']}"
            }
        
        print(f"Query passed guardrail: {result['category']}")
        return {
            "guardrail_passed": True,
            "guardrail_reason": result["reason"]
        }
    except Exception as e:
        print(f" Guardrail check failed: {e}")
        return {
            "guardrail_passed": True,
            "guardrail_reason": f"Guardrail error: {str(e)}"
        }

def node_retrieve(state: ChatState):
    """Second step: Retrieve relevant context from vector DB (only if guardrail passed)"""
    if not state.get("guardrail_passed", True):
        return {} 
    chat_history: list  # List of previous messages for context

def retrieve_docs(query: str, k: int = 5):
    try:
        col = get_collection("readrover-knowledge")
        qv = azure_client.embed_texts([query])[0]
        res = col.query(query_embeddings=[qv], n_results=k)

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]

        formatted = []
        for d, m in zip(docs, metas):
            formatted.append(f"[DOC:{m.get('source', 'unknown')}:{m.get('chunk', 0)}]\n{d}")

        logger.debug(f"Retrieved {len(formatted)} documents")
        return "\n\n".join(formatted)
    except Exception as e:
        logger.error(f"Failed to retrieve documents: {e}")
        return ""


def retrieve_books(query: str, k: int = 5):
    try:
        col = get_collection("readrover-books")
        qv = azure_client.embed_texts([query])[0]
        res = col.query(query_embeddings=[qv], n_results=k)

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]

        formatted = []
        for d, m in zip(docs, metas):
            book_info = [f"BOOK:{m.get('book_id')}"]
            
            if m.get('title'):
                book_info.append(f"Title: {m.get('title')}")
            if m.get('author'):
                book_info.append(f"Author: {m.get('author')}")
            if m.get('category'):
                book_info.append(f"Category: {m.get('category')}")
            
            header = "[" + " | ".join(book_info) + "]"
            formatted.append(f"{header}\n{d}")

        logger.debug(f"Retrieved {len(formatted)} books")
        return "\n\n".join(formatted)
    except Exception as e:
        logger.error(f"Failed to retrieve books: {e}")
        return ""

def retrieve_docs(query: str, k: int = 5):
    try:
        col = get_collection("readrover-knowledge")
        qv = azure_client.embed_texts([query])[0]
        res = col.query(query_embeddings=[qv], n_results=k)

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]

        formatted = []
        for d, m in zip(docs, metas):
            formatted.append(f"[DOC:{m.get('source', 'unknown')}:{m.get('chunk', 0)}]\n{d}")

        logger.debug(f"Retrieved {len(formatted)} documents")
        return "\n\n".join(formatted)
    except Exception as e:
        logger.error(f"Failed to retrieve documents: {e}")
        return ""


def retrieve_books(query: str, k: int = 5):
    try:
        col = get_collection("readrover-books")
        qv = azure_client.embed_texts([query])[0]
        res = col.query(query_embeddings=[qv], n_results=k)

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]

        formatted = []
        for d, m in zip(docs, metas):
            book_info = [f"BOOK:{m.get('book_id')}"]
            
            if m.get('title'):
                book_info.append(f"Title: {m.get('title')}")
            if m.get('author'):
                book_info.append(f"Author: {m.get('author')}")
            if m.get('category'):
                book_info.append(f"Category: {m.get('category')}")
            
            header = "[" + " | ".join(book_info) + "]"
            formatted.append(f"{header}\n{d}")

        logger.debug(f"Retrieved {len(formatted)} books")
        return "\n\n".join(formatted)
    except Exception as e:
        logger.error(f"Failed to retrieve books: {e}")
        return ""

def node_retrieve(state: ChatState):
    q = state["query"]

    docs_context = retrieve_docs(q)
    books_context = retrieve_books(q)

    combined = (
        "### Knowledge Base ###\n" + docs_context +
        "\n\n### Books ###\n" + books_context
    )

    return {"context": combined}

    try:
        col = get_collection("readrover-books")
        qv = embed_texts([state["query"]])[0]
        res = col.query(query_embeddings=[qv], n_results=5)
        
        docs = res.get("documents", [[]])
        metas = res.get("metadatas", [[]])
        
        if not docs or not docs[0]:
            context = "No relevant documents found in the knowledge base."
        else:
            docs_list = docs[0] if isinstance(docs[0], list) else docs
            metas_list = metas[0] if isinstance(metas[0], list) else metas
            
            context = "\n\n".join(
                f"[{m.get('source', 'doc') if m else 'doc'}#{m.get('chunk', 0) if m else 0}] {d}" 
                for d, m in zip(docs_list, metas_list)
            )
        
        return {"context": context}
    except Exception as e:
        debug_print(f"Error in node_retrieve: {e}")
        return {"context": f"Error retrieving context: {str(e)}"}

def node_generate(state: ChatState):
    """Third step: Generate answer with GPT-4o main model (only if guardrail passed)"""
    if not state.get("guardrail_passed", True):
        return {}  # Answer already set by guardrail
    
    system_prompt = """You are a helpful library assistant for ReadRover. 
Use only the provided context to answer questions about books.
Be friendly, concise, and helpful."""
    
    user_prompt = f"Question: {state['query']}\n\nContext:\n{state['context']}"
    
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
        temperature=0.4,
    # system_prompt = (
    #     "You are ReadRover, a helpful library assistant.\n"
    #     "Use ONLY the provided context to answer questions about books and library services.\n"
    #     "When recommending books, always include:\n"
    #     "- Title\n"
    #     "- Author (if available)\n"
    #     "- Category/Genre (if available)\n"
    #     "- Brief description based on the content\n"
    #     "Format book recommendations clearly and mention the author prominently.\n"
    # )
    )

    user_prompt = f"Question: {state['query']}\n\nContext:\n{state['context']}"
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        answer = azure_client.chat_completion(messages, temperature=settings.temperature)
        logger.debug("Generated answer successfully")
        return {"answer": answer}
    except Exception as e:
        logger.error(f"Failed to generate answer: {e}")
        return {"answer": "I apologize, but I'm having trouble generating a response right now."}


def node_generate_stream(state: ChatState):
    """Generator function for streaming responses (only if guardrail passed)"""
    if not state.get("guardrail_passed", True):
        # If blocked, just yield the rejection message
        yield state.get("answer", "Request blocked by content filter.")
        return
    
    try:
        print("Starting node_generate_stream with GPT-4o")
        system_prompt = """You are a helpful library assistant for ReadRover. 
Use only the provided context to answer questions about books.
Be friendly, concise, and helpful."""
        
        user_prompt = f"Question: {state['query']}\n\nContext:\n{state['context']}"
        # system_prompt = "You are a helpful library assistant. Use the provided context and chat history to give relevant, contextual answers."
        
        # Build conversation with history
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add chat history for context
        chat_history = state.get('chat_history', [])
        for msg in chat_history[-6:]:  # Keep last 6 messages (3 exchanges) for context
            messages.append(msg)
        
        # Add current context and query
        user_prompt = f"Context from documents:\n{state['context']}\n\nQuestion: {state['query']}"
        messages.append({"role": "user", "content": user_prompt})
        
        stream = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0.4,
            stream=True
        )
        
        for chunk in stream:
            chunk_count += 1
            if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        debug_print(f"Error in node_generate_stream: {e}")
        yield f"Error generating response: {str(e)}"

def node_generate_stream(state: ChatState):
    """Generator function for streaming responses"""
    try:
        system_prompt = "You are a helpful library assistant. Use the provided context and chat history to give relevant, contextual answers."
        
        # Build conversation with history
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add chat history for context
        chat_history = state.get('chat_history', [])
        for msg in chat_history[-6:]:  # Keep last 6 messages (3 exchanges) for context
            messages.append(msg)
        
        # Add current context and query
        user_prompt = f"Context from documents:\n{state['context']}\n\nQuestion: {state['query']}"
        messages.append({"role": "user", "content": user_prompt})
        
        stream = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0.4,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        debug_print(f"Error in node_generate_stream: {e}")
        yield f"Error generating response: {str(e)}"

def build_graph():
    """Build LangGraph with guardrail as first gate"""
    g = StateGraph(ChatState)
    
    # Add nodes in order: guardrail -> retrieve -> generate
    g.add_node("guardrail", node_guardrail)
    g.add_node("retrieve", node_retrieve)
    g.add_node("generate", node_generate)
    
    # Define edges
    g.add_edge("guardrail", "retrieve")
    g.add_edge("retrieve", "generate")
    
    # Start with guardrail check
    g.set_entry_point("guardrail")
    g.set_finish_point("generate")
    
    return g.compile()


graph = build_graph()


def ask(query: str) -> str:
    """Ask a question through the full pipeline with guardrail"""
    result = graph.invoke({
        "query": query, 
        "context": "", 
        "answer": "",
        "guardrail_passed": True,
        "guardrail_reason": ""
    })
    return result["answer"]

def ask_stream(query: str):
    """Stream-enabled version with guardrail check first"""
    try:
        print(f"🚀 Starting ask_stream for query: {query}")
        
        # Step 1: Guardrail check with GPT-4o-mini
        print("🛡️ Step 1: Guardrail check...")
        guardrail_result = check_guardrail(query)
        
        if not guardrail_result["passed"]:
            print(f"🚫 Query blocked by guardrail: {guardrail_result['reason']}")
            yield f"I apologize, but I cannot process this request. "
            yield f"Reason: {guardrail_result['reason']}"
            return
        
        print(f"✅ Guardrail passed: {guardrail_result['category']}")
        
        # Step 2: Retrieve context
        print("📚 Step 2: Retrieving context from ChromaDB...")
        col = get_collection("readrover-books")
        qv = embed_texts([query])[0]
        res = col.query(query_embeddings=[qv], n_results=5)
        
        # Safe access to documents and metadatas
        docs = res.get("documents", [[]])
        metas = res.get("metadatas", [[]])
        
        # Check if we have any results
        if not docs or not docs[0]:
            context = "No relevant documents found in the knowledge base."
        else:
            docs_list = docs[0] if isinstance(docs[0], list) else docs
            metas_list = metas[0] if isinstance(metas[0], list) else metas
            
            context = "\n\n".join(
                f"[{m.get('source', 'doc') if m else 'doc'}#{m.get('chunk', 0) if m else 0}] {d}" 
                for d, m in zip(docs_list, metas_list)
            )
        
        # Create state for streaming with chat history
        state = {
            "query": query, 
            "context": context, 
            "answer": "",
            "guardrail_passed": True,
            "guardrail_reason": guardrail_result["reason"]
            "chat_history": chat_history or []
        }
        
        # Stream the response
        for chunk in node_generate_stream(state):
            yield chunk
            
    except Exception as e:
        print(f"❌ Error in ask_stream: {e}")
        yield f"Error processing query: {str(e)}"
