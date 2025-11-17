import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# Enable debug logging by setting environment variable: DEBUG_RAG=true
DEBUG_RAG = os.environ.get("DEBUG_RAG", "false").lower() == "true"

def debug_print(*args, **kwargs):
    """Print debug information only if DEBUG_RAG is enabled"""
    if DEBUG_RAG:
        print("[DEBUG]", *args, **kwargs)

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, add_messages
from langgraph.graph.message import AnyMessage
from langgraph.checkpoint.memory import MemorySaver

from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import get_client, get_main_model, embed_texts, check_guardrail
from src.core.config import settings
from src.core.logger import get_logger
from src.core.chat_session import session_manager

logger = get_logger(__name__)

# Do NOT initialize Azure/OpenAI client at import time — fetch lazily inside functions


class ChatState(TypedDict):
    query: str
    context: str
    answer: str
    guardrail_passed: bool
    guardrail_reason: str
    chat_history: list

def node_guardrail(state: ChatState):
    """First gate: Check query with GPT-4o-mini guardrail"""
    try:
        # Pass chat history to guardrail for context-aware evaluation
        chat_history = state.get("chat_history", [])
        result = check_guardrail(state["query"], chat_history)
        
        if not result["passed"]:
            # Query blocked by guardrail
            print(f" Query blocked: {result['reason']}")
            return {
                "guardrail_passed": False,
                "guardrail_reason": result["reason"],
                "answer": f"I apologize, but I cannot process this request. Reason: {result['reason']}"
            }
        
        print(f" Query passed guardrail: {result['category']}")
        return {
            "guardrail_passed": True,
            "guardrail_reason": result["reason"]
        }
    except Exception as e:
        print(f"Guardrail check failed: {e}")
        return {
            "guardrail_passed": True,
            "guardrail_reason": f"Guardrail error: {str(e)}"
        }

def node_retrieve(state: ChatState):
    """Second step: Retrieve relevant context from vector DB (only if guardrail passed)"""
    if not state.get("guardrail_passed", True):
        return {}
    
    try:
        query = state["query"]
        qv = embed_texts([query])[0]
        debug_print(f"Generated embedding with {len(qv)} dimensions")
        
        # Retrieve from books collection with error handling
        books_res = {"documents": [[]], "metadatas": [[]]}
        try:
            books_col = get_collection("readrover-books")
            books_res = books_col.query(query_embeddings=[qv], n_results=3)
            debug_print(f"Books query successful: {len(books_res.get('documents', [[]])[0])} results")
        except Exception as e:
            logger.warning(f"Failed to query books collection: {e}")
            debug_print(f"Books collection error: {e}")
        
        # Retrieve from knowledge/documentation collection with error handling
        knowledge_res = {"documents": [[]], "metadatas": [[]]}
        try:
            knowledge_col = get_collection("readrover-knowledge")
            knowledge_res = knowledge_col.query(query_embeddings=[qv], n_results=3)
            debug_print(f"Knowledge query successful: {len(knowledge_res.get('documents', [[]])[0])} results")
        except Exception as e:
            logger.warning(f"Failed to query knowledge collection: {e}")
            debug_print(f"Knowledge collection error: {e}")
        
        # Format books context
        books_docs = books_res.get("documents", [[]])
        books_metas = books_res.get("metadatas", [[]])
        books_context = ""
        
        if books_docs and books_docs[0]:
            books_list = books_docs[0] if isinstance(books_docs[0], list) else books_docs
            books_meta_list = books_metas[0] if isinstance(books_metas[0], list) else books_metas
            
            books_context = "### Books ###\n" + "\n\n".join(
                f"[Book: {m.get('title', 'Unknown') if m else 'Unknown'}] {d}" 
                for d, m in zip(books_list, books_meta_list)
            )
        
        # Format knowledge/documentation context
        knowledge_docs = knowledge_res.get("documents", [[]])
        knowledge_metas = knowledge_res.get("metadatas", [[]])
        knowledge_context = ""
        
        if knowledge_docs and knowledge_docs[0]:
            knowledge_list = knowledge_docs[0] if isinstance(knowledge_docs[0], list) else knowledge_docs
            knowledge_meta_list = knowledge_metas[0] if isinstance(knowledge_metas[0], list) else knowledge_metas
            
            knowledge_context = "### Documentation ###\n" + "\n\n".join(
                f"[Doc: {m.get('source', 'doc') if m else 'doc'}#{m.get('chunk', 0) if m else 0}] {d}" 
                for d, m in zip(knowledge_list, knowledge_meta_list)
            )
        
        # Combine both contexts
        combined_context = ""
        if books_context:
            combined_context += books_context
        if knowledge_context:
            if combined_context:
                combined_context += "\n\n"
            combined_context += knowledge_context
        
        if not combined_context:
            combined_context = "No relevant documents found in the knowledge base."
        
        return {"context": combined_context}
    except Exception as e:
        debug_print(f"Error in node_retrieve: {e}")
        return {"context": f"Error retrieving context: {str(e)}"}

def node_generate(state: ChatState):
    """Third step: Generate answer with GPT-4o main model (only if guardrail passed)"""
    if not state.get("guardrail_passed", True):
        return {}  # Answer already set by guardrail
    
    system_prompt = """You are a helpful library assistant for ReadRover. 

IMPORTANT: You have access to two sources of information:
1. The provided context from the knowledge base (books and documentation)
2. The conversation history showing what the user has previously said

When answering:
- If the question refers to something the user mentioned earlier (e.g., "which book do I like", "tell me more about it"), use the conversation history to understand what they're referring to
- If the question is about finding new books or library procedures, use the provided context
- Be friendly, concise, and helpful
- If the user asks about their preferences or previous mentions, acknowledge what they said in the conversation"""
    
    user_prompt = f"Question: {state['query']}\n\nContext from Knowledge Base:\n{state['context']}"
    
    client = get_client()
    model = get_main_model()

    # Build messages with chat history
    messages = [{"role": "system", "content": system_prompt}]
    
    # Add chat history for context
    chat_history = state.get('chat_history', [])
    for msg in chat_history[-6:]:  # Keep last 6 messages
        if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
            messages.append({"role": msg["role"], "content": msg["content"]})
    
    # Add current query
    messages.append({"role": "user", "content": user_prompt})

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.4,
    )
    return {"answer": resp.choices[0].message.content}


def node_generate_stream(state: ChatState):
    """Generator function for streaming responses (only if guardrail passed)"""
    if not state.get("guardrail_passed", True):
        # If blocked, just yield the rejection message
        yield state.get("answer", "Request blocked by content filter.")
        return
    
    try:
        debug_print("Starting node_generate_stream with GPT-4o")
        system_prompt = """You are a helpful library assistant for ReadRover. 

IMPORTANT: You have access to two sources of information:
1. The provided context from the knowledge base (books and documentation)
2. The conversation history showing what the user has previously said

When answering:
- If the question refers to something the user mentioned earlier (e.g., "which book do I like", "tell me more about it"), use the conversation history to understand what they're referring to
- If the question is about finding new books or library procedures, use the provided context
- Be friendly, concise, and helpful
- If the user asks about their preferences or previous mentions, acknowledge what they said in the conversation"""
        
        user_prompt = f"Question: {state['query']}\n\nContext from Knowledge Base:\n{state['context']}"
        
        # Build conversation with history
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add chat history for context
        chat_history = state.get('chat_history', [])
        for msg in chat_history[-6:]:  # Keep last 6 messages (3 exchanges) for context
            # Validate message format
            if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
                messages.append({"role": msg["role"], "content": msg["content"]})
        
        # Add current context and query
        messages.append({"role": "user", "content": user_prompt})
        
        client = get_client()
        model = get_main_model()

        stream = client.chat.completions.create(
            model=model,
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
        "guardrail_reason": "",
        "chat_history": []
    })
    return result["answer"]


def ask_stream(query: str, session_id: str = None):
    """Stream-enabled version with guardrail check first"""
    try:
        debug_print(f" Starting ask_stream for query: {query}")
        
        # Get or create session
        session = session_manager.get_or_create_session(session_id) if session_id else None
        chat_history = session.get_history_for_llm() if session else []
        
        # Step 1: Guardrail check with GPT-4o-mini (include chat history for context)
        print("Step 1: Guardrail check")
        guardrail_result = check_guardrail(query, chat_history)
        
        if not guardrail_result["passed"]:
            # Query blocked - yield rejection message
            print(f" Blocked: {guardrail_result['reason']}")
            yield f"I apologize, but I cannot process this request. Reason: {guardrail_result['reason']}"
            return
        
        print(f"Guardrail passed: {guardrail_result['category']}")
        
        # Step 2: Retrieve context from both collections
        print("Step 2: Retrieving context from vector DB")
        try:
            qv = embed_texts([query])[0]
            debug_print(f"Generated embedding with {len(qv)} dimensions")
            
            # Retrieve from books collection with error handling
            books_res = {"documents": [[]], "metadatas": [[]]}
            try:
                books_col = get_collection("readrover-books")
                books_res = books_col.query(query_embeddings=[qv], n_results=3)
                debug_print(f"Books query successful: {len(books_res.get('documents', [[]])[0])} results")
            except Exception as e:
                logger.warning(f"Failed to query books collection: {e}")
                debug_print(f"Books collection error: {e}")
            
            # Retrieve from knowledge/documentation collection with error handling
            knowledge_res = {"documents": [[]], "metadatas": [[]]}
            try:
                knowledge_col = get_collection("readrover-knowledge")
                knowledge_res = knowledge_col.query(query_embeddings=[qv], n_results=3)
                debug_print(f"Knowledge query successful: {len(knowledge_res.get('documents', [[]])[0])} results")
            except Exception as e:
                logger.warning(f"Failed to query knowledge collection: {e}")
                debug_print(f"Knowledge collection error: {e}")
            
            # Format books context
            books_docs = books_res.get("documents", [[]])
            books_metas = books_res.get("metadatas", [[]])
            books_context = ""
            
            if books_docs and books_docs[0]:
                books_list = books_docs[0] if isinstance(books_docs[0], list) else books_docs
                books_meta_list = books_metas[0] if isinstance(books_metas[0], list) else books_metas
                
                books_context = "### Books ###\n" + "\n\n".join(
                    f"[Book: {m.get('title', 'Unknown') if m else 'Unknown'}] {d}" 
                    for d, m in zip(books_list, books_meta_list)
                )
            
            # Format knowledge/documentation context
            knowledge_docs = knowledge_res.get("documents", [[]])
            knowledge_metas = knowledge_res.get("metadatas", [[]])
            knowledge_context = ""
            
            if knowledge_docs and knowledge_docs[0]:
                knowledge_list = knowledge_docs[0] if isinstance(knowledge_docs[0], list) else knowledge_docs
                knowledge_meta_list = knowledge_metas[0] if isinstance(knowledge_metas[0], list) else knowledge_metas
                
                knowledge_context = "### Documentation ###\n" + "\n\n".join(
                    f"[Doc: {m.get('source', 'doc') if m else 'doc'}#{m.get('chunk', 0) if m else 0}] {d}" 
                    for d, m in zip(knowledge_list, knowledge_meta_list)
                )
            
            # Combine both contexts
            context = ""
            if books_context:
                context += books_context
            if knowledge_context:
                if context:
                    context += "\n\n"
                context += knowledge_context
            
            if not context:
                context = "No relevant documents found in the knowledge base, but I can still help with general book recommendations and library information."
            
            print(f" Retrieved context: {len(context)} chars")
        except Exception as e:
            debug_print(f"Error retrieving context: {e}")
            logger.error(f"Context retrieval failed: {e}")
            context = "I'm having trouble accessing the full database right now, but I can still provide general book recommendations and help with library-related questions."
        
        # Step 3: Stream generation with GPT-4o
        print("Step 3: Streaming response with GPT-4o")
        state = {
            "query": query,
            "context": context,
            "answer": "",
            "guardrail_passed": True,
            "guardrail_reason": guardrail_result["reason"],
            "chat_history": chat_history
        }
        
        # Collect full response while streaming
        full_response = ""
        for chunk in node_generate_stream(state):
            full_response += chunk
            yield chunk
        
        # Store the conversation in session history
        if session:
            session.add_message("user", query)
            session.add_message("assistant", full_response)
            
    except Exception as e:
        debug_print(f"Error in ask_stream: {e}")
        yield f"Error processing request: {str(e)}"


def get_chat_history(session_id: str) -> list:
    """Get chat history for a session"""
    session = session_manager.get_or_create_session(session_id)
    return session.get_history_for_llm()
