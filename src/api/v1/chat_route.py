from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, status
from src.schemas.chat import ChatRequest, ChatResponse
from src.rag.pipeline import graph, ask_stream, get_chat_history
from src.core.chat_session import session_manager
from src.core.logger import get_logger
from src.utils.helpers import generate_id
import json
import asyncio
import uuid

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
    """Manually cleanup sessions."""
    removed_count = session_manager.cleanup_expired_sessions()
    return {"message": f"Removed {removed_count} expired sessions"}

@router.websocket("/chat/ws")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint for real-time chat with LangGraph memory."""
    await websocket.accept()
    
    # Generate unique session ID for this WebSocket connection
    session_id = str(uuid.uuid4())
    print(f"💬 New WebSocket session: {session_id}")
    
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

            # Ensure that the message contains a query
            if "query" not in message_data:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Missing 'query' field in message"
                }))
                continue
            
            query = message_data["query"]
            print(f"📨 WebSocket query: {query} [Session: {session_id[:8]}...]")
            
            # Send acknowledgment that we received the query
            await websocket.send_text(json.dumps({
                "type": "message_received",
                "role": "user",
                "content": query,
                "session_id": session_id
            }))
            
            # Process the query and send a streaming response
            full_response = ""
            try:
                # Start sending chunks to the client as the response is processed
                for chunk in ask_stream(query, session_id):
                    full_response += chunk
                    # Send a chunk to the client
                    await websocket.send_text(json.dumps({
                        "type": "message",
                        "role": "assistant",
                        "chunk": chunk,
                        "content": full_response,
                        "streaming": True,
                        "session_id": session_id
                    }))
                    # Small delay to prevent overwhelming the client
                    await asyncio.sleep(0.01)
                
                # Get message count from session history
                history = get_chat_history(session_id)
                message_count = len(history)

                # Send final complete message with metadata
                await websocket.send_text(json.dumps({
                    "type": "message",
                    "role": "assistant", 
                    "content": full_response,
                    "streaming": False,
                    "complete": True,
                    "metadata": {
                        "user_query": query,
                        "session_id": session_id,
                        "message_count": message_count
                    }
                }))
                print(f" Completed response for: {query[:50]}{'...' if len(query) > 50 else ''} [Messages: {message_count}]")
                
            except Exception as e:
                # Send error response if something goes wrong during streaming
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Error processing query: {str(e)}"
                }))
                
    except WebSocketDisconnect:
        print(f"💬 WebSocket client disconnected [Session: {session_id}]")
    except Exception as e:
        print(f"❌ WebSocket error: {e}")
        await websocket.close(code=1000)
