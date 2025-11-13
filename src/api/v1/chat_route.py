from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from src.schemas.chat import ChatRequest, ChatResponse
from src.rag.pipeline import graph, ask_stream
import json
import asyncio

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint that uses RAG to answer questions."""
    try:
        # Execute the RAG pipeline
        result = graph.invoke({
            "query": request.query,
            "context": "",
            "answer": ""
        })
        
        return ChatResponse(
            query=request.query,
            answer=result["answer"],
            context=result["context"],
            sources=[]  # You can extract sources from context if needed
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")

@router.websocket("/chat/ws")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint for real-time chat with RAG streaming."""
    await websocket.accept()
    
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
            print(f"📨 WebSocket query: {query}")
            
            # Send acknowledgment that we received the query
            await websocket.send_text(json.dumps({
                "type": "query_received",
                "query": query
            }))
            
            # Send streaming response
            full_response = ""
            try:
                for chunk in ask_stream(query):
                    full_response += chunk
                    await websocket.send_text(json.dumps({
                        "type": "chunk",
                        "content": chunk,
                        "full_response": full_response
                    }))
                    # Small delay to prevent overwhelming the client
                    await asyncio.sleep(0.01)
                
                # Send completion message
                await websocket.send_text(json.dumps({
                    "type": "complete",
                    "query": query
                }))
                print(f"✅ Completed response for: {query[:50]}{'...' if len(query) > 50 else ''}")
                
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
