from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from src.schemas.chat import ChatRequest, ChatResponse
from src.rag.pipeline import graph, ask_stream
from src.core.chat_session import session_manager
import json
import asyncio
"""Chat API routes."""
from fastapi import APIRouter, HTTPException, status
from src.schemas.chat import ChatRequest, ChatResponse
from src.rag.pipeline import graph
from src.core.logger import get_logger
from src.utils.helpers import generate_id

logger = get_logger(__name__)
router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint that uses RAG to answer questions about books and library resources."""
    request_id = generate_id()
    logger.info(f"Processing chat request {request_id}: {request.query[:100]}...")
    
    try:
        # Validate request
        if not request.query or not request.query.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty"
            )
        
        # Process with RAG pipeline
        result = graph.invoke({
            "query": request.query.strip(),
            "context": "",
            "answer": ""
        })
        
        logger.info(f"Successfully processed chat request {request_id}")
        
        return ChatResponse(
            query=request.query,
            answer=result["answer"],
            context=result.get("context", ""),
            sources=[]  # TODO: Extract sources from context
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")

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
    """WebSocket endpoint for real-time chat with RAG streaming and memory."""
    await websocket.accept()
    
    # Create or get chat session for this WebSocket connection
    session = session_manager.get_or_create_session()
    print(f"💬 New WebSocket session: {session.session_id}")
    
    # Send session info to client
    await websocket.send_text(json.dumps({
        "type": "session_started",
        "session_id": session.session_id,
        "message": f"Chat session started. I'll remember our conversation!"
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
            print(f"📨 WebSocket query: {query} [Session: {session.session_id[:8]}...]")
            
            # Add user message to chat history
            session.add_message("user", query)
            
            # Send acknowledgment that we received the query
            await websocket.send_text(json.dumps({
                "type": "query_received",
                "query": query
            }))
            
            # Get chat history for context
            chat_history = session.get_history_for_llm(max_exchanges=3)
            
            # Send streaming response
            full_response = ""
            try:
                for chunk in ask_stream(query, chat_history[:-1]):  # Exclude current query from history
                    full_response += chunk
                    await websocket.send_text(json.dumps({
                        "type": "chunk",
                        "content": chunk,
                        "full_response": full_response
                    }))
                    # Small delay to prevent overwhelming the client
                    await asyncio.sleep(0.01)
                
                # Add assistant response to chat history
                session.add_message("assistant", full_response)
                
                # Send completion message with session info
                await websocket.send_text(json.dumps({
                    "type": "complete",
                    "query": query,
                    "session_id": session.session_id,
                    "message_count": len(session.messages)
                }))
                print(f"✅ Completed response for: {query[:50]}{'...' if len(query) > 50 else ''} [Messages: {len(session.messages)}]")
                
            except Exception as e:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Error processing query: {str(e)}"
                }))
                
    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")
        await websocket.close(code=1000)
