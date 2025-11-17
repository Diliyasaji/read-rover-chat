from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Request, status
import json
import asyncio
import uuid

# Logging + Helpers
from src.core.logger import get_logger
from src.utils.helpers import generate_id

# Session Manager
from src.core.chat_session import session_manager

# RAG Pipeline
from src.rag.pipeline import graph as rag_graph, ask_stream, get_chat_history

# LLM + Agent Nodes
from src.adapters.azure_openai import AzureOpenAIClient
from src.agents.engine import Engine, Edge
from src.agents.state import ChatState
from src.agents.nodes.router import RouterNode
from src.agents.nodes.clarifier import ClarifierNode
from src.agents.nodes.synthesizer import SynthesizerNode

# Schemas (for first /chat POST)
from src.schemas.chat import ChatRequest, ChatResponse

# -----------------------------
# SETUP
# -----------------------------

router = APIRouter()
log = get_logger(__name__)

# Agent Graph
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

# ============================================================================
# 1️⃣ NORMAL RAG CHAT ENDPOINT (ChatRequest → ChatResponse model)
# ============================================================================

@router.post("/chat", response_model=ChatResponse)
async def chat_rag(request: ChatRequest):
    """
    Simple RAG answer generator for library queries.
    """
    request_id = generate_id()
    log.info(f"Processing chat request {request_id}: {request.query[:100]}...")

    if not request.query or not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty"
        )

    try:
        result = rag_graph.invoke({
            "query": request.query.strip(),
            "context": "",
            "answer": ""
        })

        return ChatResponse(
            query=request.query,
            answer=result["answer"],
            context=result.get("context", ""),
            sources=[]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")

# ============================================================================
# 2️⃣ AGENT-BASED CHAT ENDPOINT (Router → Clarifier → Synthesizer)
# ============================================================================

@router.post("/chat/agent")
async def chat_agent(request: Request):
    """
    Chat endpoint using Router → Clarifier → Synthesizer agent pipeline.
    """
    body = await request.json()
    query = body.get("query")
    session_id = body.get("session_id")
    user_id = body.get("user_id")

    if not query:
        raise HTTPException(status_code=400, detail="Missing 'query' field.")

    session = session_manager.get_or_create_session(session_id)
    session_id = session.session_id
    session.add_message(role="user", content=query)

    state = ChatState(
        session_id=session_id,
        user_id=user_id,
        user_message=query,
        conversation_history=session.get_history_for_llm(max_exchanges=3)
    )

    try:
        state = engine.run(state)
    except Exception as e:
        log.exception("Engine failed")
        raise HTTPException(status_code=500, detail=f"Engine failed: {e}")

    assistant_reply = state.answer or "Sorry, I could not generate a response."
    session.add_message(role="assistant", content=assistant_reply)

    return {
        "session_id": session_id,
        "query": query,
        "answer": assistant_reply,
        "conversation_history": [
            {"role": m.role, "content": m.content}
            for m in session.get_full_history()
        ],
        "tool_results": state.tool_results,
        "visited_nodes": state.visited_nodes,
    }

# ============================================================================
# 3️⃣ SESSION MANAGEMENT
# ============================================================================

@router.get("/chat/sessions")
async def get_active_sessions():
    return {
        "active_sessions": session_manager.get_session_count(),
        "total_sessions": len(session_manager.sessions)
    }

@router.delete("/chat/sessions/{session_id}")
async def clear_session(session_id: str):
    if session_id in session_manager.sessions:
        del session_manager.sessions[session_id]
        return {"message": f"Session {session_id} cleared"}
    raise HTTPException(status_code=404, detail="Session not found")

@router.post("/chat/cleanup")
async def cleanup_expired_sessions():
    removed = session_manager.cleanup_expired_sessions()
    return {"message": f"Removed {removed} expired sessions"}

# ============================================================================
# 4️⃣ WEBSOCKET (Version 1 – Used RAG ask_stream)
# ============================================================================

@router.websocket("/chat/ws")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()

    session_id = str(uuid.uuid4())
    print(f"💬 New WebSocket session: {session_id}")

    await websocket.send_text(json.dumps({
        "type": "welcome",
        "role": "assistant",
        "content": "👋 Hello! I'm Lexi, your library assistant. How can I help you today?"
    }))

    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)

            if "query" not in msg:
                await websocket.send_text(json.dumps({"type": "error", "message": "Missing 'query' field"}))
                continue

            query = msg["query"]
            await websocket.send_text(json.dumps({
                "type": "message_received",
                "role": "user",
                "content": query,
                "session_id": session_id
            }))

            full_response = ""

            try:
                for chunk in ask_stream(query, session_id):
                    full_response += chunk
                    await websocket.send_text(json.dumps({
                        "type": "message",
                        "role": "assistant",
                        "chunk": chunk,
                        "content": full_response,
                        "streaming": True
                    }))
                    await asyncio.sleep(0.01)

                history = get_chat_history(session_id)
                await websocket.send_text(json.dumps({
                    "type": "message",
                    "role": "assistant",
                    "content": full_response,
                    "streaming": False,
                    "complete": True,
                    "metadata": {
                        "query": query,
                        "session_id": session_id,
                        "message_count": len(history)
                    }
                }))

            except Exception as e:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Error: {e}"
                }))

    except WebSocketDisconnect:
        print(f"💬 WebSocket disconnected [{session_id}]")

# ============================================================================
# 5️⃣ WEBSOCKET (Version 2 – Slightly Different Format)
# ============================================================================

@router.websocket("/chat/ws2")
async def websocket_chat_v2(websocket: WebSocket):
    await websocket.accept()

    thread_id = str(uuid.uuid4())
    print(f"New WebSocket session: {thread_id}")

    await websocket.send_text(json.dumps({
        "type": "session_started",
        "session_id": thread_id,
        "message": "Chat session started with LangGraph memory!"
    }))

    await websocket.send_text(json.dumps({
        "type": "welcome",
        "role": "assistant",
        "content": "👋 Hello! I'm ReadRover, your library assistant. How can I help you today?"
    }))

    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)

            if "query" not in msg:
                await websocket.send_text(json.dumps({"type": "error", "message": "Missing 'query'"}))
                continue

            query = msg["query"]
            await websocket.send_text(json.dumps({"type": "query_received", "query": query}))

            full = ""

            try:
                for chunk in ask_stream(query, thread_id):
                    full += chunk
                    await websocket.send_text(json.dumps({
                        "type": "chunk",
                        "content": chunk,
                        "full_response": full
                    }))
                    await asyncio.sleep(0.01)

                history = get_chat_history(thread_id)

                await websocket.send_text(json.dumps({
                    "type": "complete",
                    "query": query,
                    "session_id": thread_id,
                    "message_count": len(history)
                }))

            except Exception as e:
                await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))

    except WebSocketDisconnect:
        log.info("WebSocket disconnected")
