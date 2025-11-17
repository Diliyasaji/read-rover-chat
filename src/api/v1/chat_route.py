from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Request
import json
from typing import Dict, Any
from src.core.logger import get_logger
from src.agents.state import ChatState
from src.agents.graph import build_graph
from src.core.chat_session import session_manager
from src.utils.helpers import generate_id
import asyncio
import uuid

router = APIRouter()
log = get_logger(__name__)

# Build and initialize graph
graph = build_graph()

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
        output = graph.run({"user_message": query})
        state = ChatState(**output)
    except Exception as e:
        log.exception("Graph execution failed")
        raise HTTPException(status_code=500, detail=f"Graph failed: {e}")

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
    """WebSocket endpoint for real-time chat with agent graph and guardrail."""
    await websocket.accept()
    
    # Generate unique thread ID for this WebSocket connection
    thread_id = str(uuid.uuid4())
    print(f"🔗 New WebSocket session: {thread_id}")
    
    # Send session info to client
    await websocket.send_text(json.dumps({
        "type": "session_started",
        "session_id": thread_id,
        "message": f"Chat session started with ReadRover!"
    }))
    
    # Send welcome message from the chatbot
    welcome_message = "👋 Hello! I'm ReadRover, your library assistant. How can I help you today?"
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
            
            # Process through agent graph (includes guardrail)
            try:
                state = ChatState(
                    user_message=query,
                    session_id=thread_id,
                    conversation_history=message_data.get("history", []),
                )
                
                # Run through agent graph (guardrail -> router -> clarifier -> search -> synthesizer)
                output = graph.invoke({"user_message": query})
                state = ChatState(**output)
                
                # Send response
                await websocket.send_text(json.dumps({
                    "type": "response",
                    "query": query,
                    "answer": state.answer or "Sorry, I could not generate a response.",
                    "visited_nodes": state.visited_nodes,
                    "guardrail_passed": state.guardrail_passed,
                    "guardrail_reason": state.guardrail_reason,
                }))
                
                print(f"✅ Completed response [Nodes: {state.visited_nodes}]")
                
            except Exception as e:
                log.exception(f"Error processing query in agent graph")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Error processing query: {str(e)}"
                }))
                
    except WebSocketDisconnect:
        log.info(f"WebSocket disconnected: {thread_id}")
    except Exception as e:
        print(f"WebSocket error: {e}")
        await websocket.close(code=1000)
