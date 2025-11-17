from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Request
import json
from typing import Dict, Any
from src.core.logger import get_logger
from src.agents.state import ChatState
from src.agents.graph import build_graph
from src.chat.session_manager import SessionManager
from src.utils.helpers import generate_id
import asyncio
import uuid

router = APIRouter()
log = get_logger(__name__)

# Initialize session manager for context persistence
session_manager = SessionManager(
    expiry_seconds=60 * 60 * 3,  # 3 hours
    max_messages=50
)

# Build and initialize graph
graph = build_graph()

@router.post("/chat")
async def chat_endpoint(request: Request):
    """REST chat endpoint with session-based context."""
    body = await request.json()
    query = body.get("query")

    if not query:
        raise HTTPException(status_code=400, detail="Missing 'query' field.")

    log.info(f"Query received: {query[:120]}")

    # Get or create session
    session_id = session_manager.ensure_session(
        session_id=body.get("session_id"),
        user_id=body.get("user_id")
    )
    
    # Store user message
    session_manager.append_message(session_id, "user", query)
    
    # Get conversation history (excluding just-added message)
    conversation_history = session_manager.get_llm_ready_messages(session_id)[:-1]
    
    log.debug(f"[REST] Session: {session_id[:8]}, Context: {len(conversation_history)} messages")

    state = ChatState(
        user_message=query,
        session_id=session_id,
        user_id=body.get("user_id"),
        conversation_history=conversation_history,
    )

    try:
        state = graph.run(state)
    except Exception as e:
        log.exception("Graph execution failed")
        raise HTTPException(status_code=500, detail=f"Graph failed: {e}")

    answer = state.answer or "Sorry, I could not generate a response."
    
    # Store assistant response
    session_manager.append_message(session_id, "assistant", answer)

    return {
        "session_id": session_id,
        "query": query,
        "answer": answer,
        "tool_results": state.tool_results,
        "visited_nodes": state.visited_nodes,
        "detected_intent": state.detected_intent.value if hasattr(state.detected_intent, 'value') else state.detected_intent,
    }


@router.get("/chat/sessions")
async def get_active_sessions():
    """Get information about active chat sessions."""
    return {
        "active_sessions": len(session_manager.sessions),
        "sessions": {
            sid: {
                "message_count": len(data["messages"]),
                "created": data["created"],
                "last_updated": data["updated"]
            }
            for sid, data in session_manager.sessions.items()
        }
    }

@router.get("/chat/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    """Get conversation history for a specific session."""
    messages = session_manager.get_messages(session_id)
    if not messages:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "session_id": session_id,
        "message_count": len(messages),
        "messages": messages
    }

@router.delete("/chat/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear a specific chat session history."""
    result = session_manager.delete_session(session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"message": f"Session {session_id} cleared"}

@router.post("/chat/cleanup")
async def cleanup_expired_sessions():
    """Manually cleanup expired sessions."""
    session_manager.cleanup_expired()
    return {"message": "Expired sessions cleaned up"}

@router.websocket("/chat/ws")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint with persistent context using SessionManager."""
    await websocket.accept()
    
    # Create session for this WebSocket connection
    session_id = session_manager.create_session()
    log.info(f"🔗 New WebSocket session: {session_id}")
    
    # Send session info to client
    await websocket.send_text(json.dumps({
        "type": "session_started",
        "session_id": session_id,
        "message": "Chat session started with ReadRover!"
    }))
    
    # Send welcome message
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
            
            # Handle feedback messages
            if message_data.get("type") == "feedback":
                log.info(f"📊 Feedback received: {message_data.get('feedback')} for {message_data.get('message_id')}")
                # TODO: Store feedback in database for analytics
                continue
            
            # Handle regular query messages
            if "query" not in message_data:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Missing 'query' field in message"
                }))
                continue
            
            query = message_data["query"]
            log.info(f"📨 WebSocket query: {query[:100]} [Session: {session_id[:8]}...]")
            
            # Store user message in session
            session_manager.append_message(session_id, "user", query)
            
            # Get conversation history for context
            conversation_history = session_manager.get_llm_ready_messages(session_id)
            # Remove the just-added user message from history (will be in user_message field)
            conversation_history = conversation_history[:-1]
            
            log.debug(f"[WebSocket] Context: {len(conversation_history)} previous messages")
            
            # Send acknowledgment
            await websocket.send_text(json.dumps({
                "type": "query_received",
                "query": query
            }))
            
            # Send progress update - Guardrail check
            await websocket.send_text(json.dumps({
                "type": "progress",
                "status": "Checking query safety and detecting intent..."
            }))
            
            # Process through agent graph
            try:
                state = ChatState(
                    user_message=query,
                    session_id=session_id,
                    conversation_history=conversation_history,
                )
                
                # Run through agent graph
                state = graph.run(state)
                
                answer = state.answer or "Sorry, I could not generate a response."
                
                # Store assistant response in session
                session_manager.append_message(session_id, "assistant", answer)
                
                # Send response
                await websocket.send_text(json.dumps({
                    "type": "response",
                    "query": query,
                    "answer": answer,
                    "visited_nodes": state.visited_nodes,
                    "guardrail_passed": state.guardrail_passed,
                    "guardrail_reason": state.guardrail_reason,
                    "detected_intent": state.detected_intent.value if hasattr(state.detected_intent, 'value') else state.detected_intent,
                    "session_id": session_id
                }))
                
                log.info(f"✅ WebSocket response sent [Nodes: {state.visited_nodes}]")
                
            except Exception as e:
                log.exception(f"Error processing query in agent graph")
                error_msg = f"Error processing query: {str(e)}"
                
                # Store error in session
                session_manager.append_message(session_id, "assistant", error_msg)
                
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": error_msg
                }))
                
    except WebSocketDisconnect:
        log.info(f"WebSocket disconnected: {session_id}")
        # Keep session in memory for potential reconnection
    except Exception as e:
        log.exception(f"WebSocket error: {e}")
        try:
            await websocket.close(code=1000)
        except:
            pass
