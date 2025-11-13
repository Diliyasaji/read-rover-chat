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
from src.adapters.azure_openai import get_azure_client, embed_texts
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)
azure_client = get_azure_client()

class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    context: str
    answer: str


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
    # Get the latest user message
    messages = state["messages"]
    if not messages:
        return {"context": "No query provided"}
    
    # Find the last user message
    user_query = None
    for msg in reversed(messages):
        if msg.type == "human":
            user_query = msg.content
            break
    
    if not user_query:
        return {"context": "No user query found"}

    docs_context = retrieve_docs(user_query)
    books_context = retrieve_books(user_query)

    combined = (
        "### Knowledge Base ###\n" + docs_context +
        "\n\n### Books ###\n" + books_context
    )

    return {"context": combined}

def node_generate(state: ChatState):
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
    
    system_prompt = (
        "You are ReadRover, a helpful library assistant.\n"
        "Use ONLY the provided context to answer questions about books and library services.\n"
        "When recommending books, always include:\n"
        "- Title\n"
        "- Author (if available)\n"
        "- Category/Genre (if available)\n"
        "- Brief description based on the content\n"
        "Format book recommendations clearly and mention the author prominently.\n"
    )

    # Build conversation history with context
    messages_for_llm = [SystemMessage(content=system_prompt)]
    
    # Add recent conversation history (last 6 messages)
    recent_messages = state["messages"][-6:] if len(state["messages"]) > 6 else state["messages"]
    for msg in recent_messages:
        messages_for_llm.append(msg)
    
    # Add context information to the last user message
    if state.get("context"):
        context_info = f"\n\nRelevant Context:\n{state['context']}"
        # Update the last human message with context
        if messages_for_llm and isinstance(messages_for_llm[-1], HumanMessage):
            messages_for_llm[-1].content += context_info

    try:
        # Convert to format expected by Azure OpenAI
        messages_dict = []
        for msg in messages_for_llm:
            if isinstance(msg, SystemMessage):
                messages_dict.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                messages_dict.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                messages_dict.append({"role": "assistant", "content": msg.content})
        
        answer = azure_client.chat_completion(messages_dict, temperature=settings.temperature)
        logger.debug("Generated answer successfully")
        
        # Return the AI message to be added to state
        return {"messages": [AIMessage(content=answer)], "answer": answer}
        
    except Exception as e:
        logger.error(f"Failed to generate answer: {e}")
        error_msg = "I apologize, but I'm having trouble generating a response right now."
        return {"messages": [AIMessage(content=error_msg)], "answer": error_msg}


def node_generate_stream(state: ChatState):
    """Generator function for streaming responses using LangGraph state"""
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
    
    try:
        system_prompt = "You are ReadRover, a helpful library assistant. Use the provided context and chat history to give relevant, contextual answers about books and library services."
        
        # Build conversation history with context
        messages_for_llm = [{"role": "system", "content": system_prompt}]
        
        # Add recent conversation history (last 6 messages)
        recent_messages = state["messages"][-6:] if len(state["messages"]) > 6 else state["messages"]
        for msg in recent_messages:
            if hasattr(msg, 'type'):
                if msg.type == "human":
                    messages_for_llm.append({"role": "user", "content": msg.content})
                elif msg.type == "ai":
                    messages_for_llm.append({"role": "assistant", "content": msg.content})
            elif hasattr(msg, 'role'):  # Fallback for dict messages
                messages_for_llm.append(msg)
        
        # Add context to the last user message if available
        if state.get("context") and messages_for_llm:
            # Find the last user message and enhance it with context
            for i in range(len(messages_for_llm) - 1, -1, -1):
                if messages_for_llm[i].get("role") == "user":
                    messages_for_llm[i]["content"] += f"\n\nRelevant Context:\n{state['context']}"
                    break
        
        # Stream the response
        stream = azure_client._client.chat.completions.create(
            model=settings.azure_openai_chat_deployment,
            messages=messages_for_llm,
            temperature=settings.temperature,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        logger.error(f"Error in node_generate_stream: {e}")
        yield f"Error generating response: {str(e)}"

def build_graph():
    # Create memory saver for checkpointing
    memory = MemorySaver()
    
    g = StateGraph(ChatState)
    g.add_node("retrieve", node_retrieve)
    g.add_node("generate", node_generate)
    g.add_edge("retrieve", "generate")
    g.set_entry_point("retrieve")
    g.set_finish_point("generate")
    
    # Compile with checkpointing for memory
    return g.compile(checkpointer=memory)

# Create the graph with memory
graph = build_graph()


def ask(query: str, thread_id: str = "default") -> str:
    """Ask a question using LangGraph with memory"""
    from langchain_core.messages import HumanMessage
    
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"messages": [HumanMessage(content=query)]}, 
        config=config
    )
    return result["answer"]

def ask_stream(query: str, thread_id: str = "default"):
    """Stream-enabled version using LangGraph memory"""
    from langchain_core.messages import HumanMessage, AIMessage
    
    try:
        config = {"configurable": {"thread_id": thread_id}}
        
        # Get existing conversation state
        current_state = graph.get_state(config)
        existing_messages = []
        if current_state and current_state.values.get("messages"):
            existing_messages = current_state.values["messages"]
        
        # Add new user message to existing conversation
        all_messages = existing_messages + [HumanMessage(content=query)]
        
        # Create state with all messages for context retrieval
        state_for_retrieve = {"messages": all_messages}
        
        # Get context using retrieve node
        retrieve_result = node_retrieve(state_for_retrieve)
        
        # Create complete state with context for streaming
        state_with_context = {
            "messages": all_messages,
            "context": retrieve_result["context"]
        }
        
        # Stream the response
        full_response = ""
        for chunk in node_generate_stream(state_with_context):
            full_response += chunk
            yield chunk
        
        # Update the graph state with the complete conversation
        try:
            graph.invoke(
                {
                    "messages": [
                        HumanMessage(content=query),
                        AIMessage(content=full_response)
                    ]
                },
                config=config
            )
        except Exception as e:
            logger.error(f"Failed to update graph state: {e}")
            
    except Exception as e:
        yield f"Error processing query: {str(e)}"

def get_chat_history(thread_id: str) -> list:
    """Get chat history for a specific thread"""
    try:
        config = {"configurable": {"thread_id": thread_id}}
        
        # Get the current state
        state = graph.get_state(config)
        if state and state.values.get("messages"):
            return [
                {"role": "user" if msg.type == "human" else "assistant", "content": msg.content}
                for msg in state.values["messages"]
            ]
        return []
    except Exception as e:
        logger.error(f"Failed to get chat history: {e}")
        return []
