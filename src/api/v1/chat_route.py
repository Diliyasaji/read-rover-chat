from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Request
import json
from typing import Dict, Any
from src.core.logger import get_logger
from src.agents.engine import Engine, Edge
from src.agents.state import ChatState
from src.agents.nodes.router import RouterNode
from src.agents.nodes.clarifier import ClarifierNode
from src.agents.nodes.synthesizer import SynthesizerNode
from src.adapters.azure_openai import AzureOpenAIClient
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from src.rag.pipeline import graph, ask_stream
from src.core.chat_session import session_manager
import json
import asyncio
"""Chat API routes."""
from fastapi import APIRouter, HTTPException, status
from src.rag.pipeline import graph
from src.core.logger import get_logger
from src.utils.helpers import generate_id

router = APIRouter()
log = get_logger(__name__)

llm_client = AzureOpenAIClient()

nodes = {
    "router": RouterNode(),
    "clarifier": ClarifierNode(),
    "synthesizer": SynthesizerNode(llm_client),
}

graph = {
    "router": [Edge("clarifier")],
    "clarifier": [Edge("synthesizer")],
}

engine = Engine(nodes, graph, entry="router")

@router.post("/chat")
async def chat_endpoint(request: Request):
    body = await request.json()
    query = body.get("query")

    if not query:
        raise HTTPException(status_code=400, detail="Missing 'query' field.")

    log.info(f"Query received: {query[:120]}")

    state = ChatState(
        user_message=query,
        session_id=body.get("session_id"),
        user_id=body.get("user_id"),
        conversation_history=[],
    )

    try:
        state = engine.run(state)
    except Exception as e:
        log.exception("Engine failed")
        raise HTTPException(status_code=500, detail=f"Engine failed: {e}")

    if not state.answer:
        state.answer = "Sorry, I could not generate a response."

    return {
        "query": query,
        "answer": state.answer,
        "tool_results": state.tool_results,
        "visited_nodes": state.visited_nodes,
    }


@router.get("/chat/sessions")
async def get_active_sessions():
    """Get information about active chat sessions."""
    return {
        "active_sessions": session_manager.get_session_count(),
        "total_sessions": len(session_manager.sessions)
    }

@router.delete("/chat/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear a specific chat session history."""
    if session_id in session_manager.sessions:
        del session_manager.sessions[session_id]
        return {"message": f"Session {session_id} cleared"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")

@router.post("/chat/cleanup")
async def cleanup_expired_sessions():
    """Manually cleanup expired sessions."""
    removed_count = session_manager.cleanup_expired_sessions()
    return {"message": f"Removed {removed_count} expired sessions"}

@router.websocket("/chat/ws")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint for real-time chat with LangGraph memory."""
    await websocket.accept()
    
    # Generate unique thread ID for this WebSocket connection
    import uuid
    thread_id = str(uuid.uuid4())
    print(f" New WebSocket session: {thread_id}")
    
    # Send session info to client
    await websocket.send_text(json.dumps({
        "type": "session_started",
        "session_id": thread_id,
        "message": f"Chat session started with LangGraph memory!"
    }))
    
    # Send welcome message from the chatbot
    welcome_message = "👋 Hello! I'm ReadRover, your library assistant. How can i help you today?"
    await websocket.send_text(json.dumps({
        "type": "welcome",
        "content": welcome_message,
        "role": "assistant"
    }))
    
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            if "query" not in message_data:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Missing 'query' field in message"
                }))
                continue
            
            query = message_data["query"]
            print(f"📨 WebSocket query: {query} [Thread: {thread_id[:8]}...]")
            
            # Send acknowledgment that we received the query
            await websocket.send_text(json.dumps({
                "type": "query_received",
                "query": query
            }))
            
            # Send streaming response using LangGraph memory
            full_response = ""
            try:
                for chunk in ask_stream(query, thread_id):
                    full_response += chunk
                    await websocket.send_text(json.dumps({
                        "type": "chunk",
                        "content": chunk,
                        "full_response": full_response
                    }))
                    # Small delay to prevent overwhelming the client
                    await asyncio.sleep(0.01)
                
                # Get message count from LangGraph state
                from src.rag.pipeline import get_chat_history
                history = get_chat_history(thread_id)
                message_count = len(history)
                
                # Send completion message with session info
                await websocket.send_text(json.dumps({
                    "type": "complete",
                    "query": query,
                    "session_id": thread_id,
                    "message_count": message_count
                }))
                print(f" Completed response for: {query[:50]}{'...' if len(query) > 50 else ''} [Messages: {message_count}]")
                
            except Exception as e:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Error processing query: {str(e)}"
                }))
                
    except WebSocketDisconnect:
        log.info("WebSocket disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")
        await websocket.close(code=1000)
