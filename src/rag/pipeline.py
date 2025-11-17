import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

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
        
        # Combine both contexts with explicit status
        combined_context = ""
        has_books = bool(books_context)
        has_docs = bool(knowledge_context)
        
        if has_books:
            combined_context += books_context
        if has_docs:
            if combined_context:
                combined_context += "\n\n"
            combined_context += knowledge_context
        
        if not combined_context:
            combined_context = "DATABASE STATUS: No books or documents found matching the query. The database search returned empty results."
        else:
            status = []
            if has_books:
                status.append("books found")
            if has_docs:
                status.append("documentation found")
            combined_context = f"DATABASE STATUS: {', '.join(status).title()}\n\n{combined_context}"
        
        return {"context": combined_context}
    except Exception as e:
        debug_print(f"Error in node_retrieve: {e}")
        return {"context": f"DATABASE STATUS: Database connection failed. Unable to access book collection at this time. Error: {str(e)}"}

def node_generate(state: ChatState):
    """Third step: Generate answer with GPT-4o main model (only if guardrail passed)"""
    if not state.get("guardrail_passed", True):
        return {}  # Answer already set by guardrail
    
    system_prompt = """You are ReadRover, a library assistant with access to a specific book database.

CRITICAL INSTRUCTIONS:
1. You can ONLY recommend books that are provided in the "Context from Knowledge Base" section
2. If NO books are found in the context, you MUST say "I don't have any books in my database that match your request"
3. NEVER make up or suggest books that aren't explicitly listed in the provided context
4. When books are found, present them with their exact titles and any available details from the context

Available information sources:
- Context from Knowledge Base: Books and documents from the ReadRover database
- Conversation history: What the user has said previously

Response rules:
- Use ONLY the books provided in the context
- If no books found: "I don't have any books in my database that match '[user query]'. You might want to check our physical collection or request new additions."
- If books found: Present them with enthusiasm and detail
- For follow-up questions about previous mentions, use conversation history"""
    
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
        system_prompt = """You are ReadRover, a library assistant with access to a specific book database.

CRITICAL INSTRUCTIONS:
1. You can ONLY recommend books that are provided in the "Context from Knowledge Base" section
2. If NO books are found in the context, you MUST say "I don't have any books in my database that match your request"
3. NEVER make up or suggest books that aren't explicitly listed in the provided context
4. When books are found, present them with their exact titles and any available details from the context

Available information sources:
- Context from Knowledge Base: Books and documents from the ReadRover database
- Conversation history: What the user has said previously

Response rules:
- Use ONLY the books provided in the context
- If no books found: "I don't have any books in my database that match '[user query]'. You might want to check our physical collection or request new additions."
- If books found: Present them with enthusiasm and detail
- For follow-up questions about previous mentions, use conversation history"""
        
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
            
            # Combine both contexts with explicit status
            context = ""
            has_books = bool(books_context)
            has_docs = bool(knowledge_context)
            
            if has_books:
                context += books_context
            if has_docs:
                if context:
                    context += "\n\n"
                context += knowledge_context
            
            if not context:
                context = "DATABASE STATUS: No books or documents found matching the query. The database search returned empty results."
            else:
                status = []
                if has_books:
                    status.append("books found")
                if has_docs:
                    status.append("documentation found")
                context = f"DATABASE STATUS: {', '.join(status).title()}\n\n{context}"
            
            print(f" Retrieved context: {len(context)} chars")
        except Exception as e:
            debug_print(f"Error retrieving context: {e}")
            logger.error(f"Context retrieval failed: {e}")
            context = "DATABASE STATUS: Database connection failed. Unable to access book collection at this time."
        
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
