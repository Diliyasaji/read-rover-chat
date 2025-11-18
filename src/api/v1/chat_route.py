from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Request, status
import json
import asyncio
import uuid

# -------- Shared imports --------
from src.core.logger import get_logger
from src.utils.helpers import generate_id

# -------- RAG (from System A) --------
from src.rag.pipeline import graph as rag_graph, ask_stream, get_chat_history

# -------- Agent pipeline (from System B) --------
from src.agents.state import ChatState
from src.agents.graph import build_graph
from src.chat.session_manager import SessionManager
from src.chat.suggestions import SuggestionEngine
from src.adapters.azure_openai import AzureOpenAIClient
from src.adapters.sql_client import SQLClient

router = APIRouter()
log = get_logger(__name__)

# ---------------------------------------------------------
# Unified Global Services
# ---------------------------------------------------------

session_manager = SessionManager(expiry_seconds=60 * 60 * 3, max_messages=50)
agent_graph = build_graph()

llm_client = AzureOpenAIClient()
sql_client = SQLClient()
suggestion_engine = SuggestionEngine(llm_client, sql_client)


# =========================================================
#  REST: Unified /chat Route
# =========================================================

@router.post("/chat")
async def chat(request: Request):
    body = await request.json()
    query = body.get("query")
    mode = body.get("mode", "agent")  # "agent" (default) or "rag"

    if not query or not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    log.info(f"Query received: {query[:120]} | mode={mode}")

    # ========== Session Setup ==========
    session_id = session_manager.ensure_session(
        session_id=body.get("session_id"),
        user_id=body.get("user_id")
    )
    session_manager.append_message(session_id, "user", query)

    # ========== MODE 1: SIMPLE RAG ==========
    if mode == "rag":
        result = rag_graph.invoke({
            "query": query,
            "context": "",
            "answer": ""
        })

        answer = result.get("answer", "No answer.")
        session_manager.append_message(session_id, "assistant", answer)

        return {
            "session_id": session_id,
            "mode": "rag",
            "query": query,
            "answer": answer,
            "context": result.get("context", ""),
            "suggestions": [],
            "tool_results": {},
            "visited_nodes": ["rag_graph.invoke"],
            "detected_intent": None
        }

    # ========== MODE 2: FULL AGENT PIPELINE ==========
    conversation_history = session_manager.get_llm_ready_messages(session_id)[:-1]

    state = ChatState(
        user_message=query,
        session_id=session_id,
        user_id=body.get("user_id"),
        conversation_history=conversation_history
    )

    try:
        state = agent_graph.run(state)
    except Exception as e:
        log.exception("Agent graph failed")
        raise HTTPException(status_code=500, detail=f"Graph failed: {e}")

    answer = state.answer or "Sorry, I could not generate a response."
    session_manager.append_message(session_id, "assistant", answer)

    # suggestions
    is_new_chat = len(conversation_history) == 0
    suggestions = (
        suggestion_engine.get_clarification_suggestions(state.missing_fields)
        if state.needs_clarification
        else suggestion_engine.get_suggestions(
            user_message=query,
            assistant_response=answer,
            detected_intent=state.detected_intent,
            conversation_history=conversation_history,
            is_new_conversation=is_new_chat
        )
    )

    return {
        "session_id": session_id,
        "mode": "agent",
        "query": query,
        "answer": answer,
        "formatted_response": getattr(state, "formatted_response", None),
        "suggestions": suggestions,
        "tool_results": state.tool_results,
        "visited_nodes": state.visited_nodes,
        "detected_intent": getattr(state.detected_intent, "value", state.detected_intent),
    }


# =========================================================
# Session Management Endpoints
# =========================================================

@router.get("/chat/sessions")
async def chat_sessions():
    return {
        "active_sessions": len(session_manager.sessions),
        "sessions": {
            sid: {
                "message_count": len(data["messages"]),
                "created": data["created"],
                "last_updated": data["updated"],
            }
            for sid, data in session_manager.sessions.items()
        }
    }


@router.get("/chat/sessions/{session_id}/messages")
async def chat_session_messages(session_id: str):
    msgs = session_manager.get_messages(session_id)
    if msgs is None:
        raise HTTPException(status_code=404, detail="Session not found")

    return {"session_id": session_id, "messages": msgs}


@router.delete("/chat/sessions/{session_id}")
async def delete_session(session_id: str):
    if session_manager.delete_session(session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"message": f"Session {session_id} cleared"}


@router.post("/chat/cleanup")
async def cleanup_sessions():
    session_manager.cleanup_expired()
    return {"message": "Expired sessions cleaned up"}


# =========================================================
#  WebSocket Chat (Streaming + Agent Pipeline)
# =========================================================

@router.websocket("/chat/ws")
async def websocket_chat(ws: WebSocket):
    await ws.accept()
    session_id = session_manager.create_session()

    log.info(f"New WebSocket session: {session_id}")

    await ws.send_text(json.dumps({
        "type": "session_started",
        "session_id": session_id,
        "message": "Chat session started!"
    }))

    await ws.send_text(json.dumps({
        "type": "welcome",
        "role": "assistant",
        "content": "Hello! I'm Lexi, your assistant. How can I help you today?"
    }))

    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)

            # Feedback message passthrough
            if data.get("type") == "feedback":
                log.info(f"Feedback received: {data}")
                continue

            if "query" not in data:
                await ws.send_text(json.dumps({
                    "type": "error",
                    "message": "Missing 'query'"
                }))
                continue

            query = data["query"]
            mode = data.get("mode", "agent")  # streaming supports both

            session_manager.append_message(session_id, "user", query)

            # Acknowledge user query
            await ws.send_text(json.dumps({
                "type": "query_received",
                "query": query
            }))

            # ========== STREAMING MODE IF mode=rag_stream ==========
            if mode == "rag_stream":
                full = ""
                for chunk in ask_stream(query, session_id):
                    full += chunk
                    await ws.send_text(json.dumps({
                        "type": "stream",
                        "chunk": chunk,
                        "content": full
                    }))
                    await asyncio.sleep(0.01)

                session_manager.append_message(session_id, "assistant", full)

                await ws.send_text(json.dumps({
                    "type": "final",
                    "content": full
                }))
                continue

            # ========== AGENT MODE ==========
            conversation_history = session_manager.get_llm_ready_messages(session_id)[:-1]

            state = ChatState(
                user_message=query,
                session_id=session_id,
                conversation_history=conversation_history,
            )

            try:
                state = agent_graph.run(state)
                answer = state.answer or "Sorry, I couldn't compute an answer."
                session_manager.append_message(session_id, "assistant", answer)

                # Suggestions
                suggestions = (
                    suggestion_engine.get_clarification_suggestions(state.missing_fields)
                    if state.needs_clarification else
                    suggestion_engine.get_suggestions(
                        user_message=query,
                        assistant_response=answer,
                        detected_intent=state.detected_intent,
                        conversation_history=conversation_history,
                        is_new_conversation=(len(conversation_history) == 0)
                    )
                )

                await ws.send_text(json.dumps({
                    "type": "response",
                    "query": query,
                    "answer": answer,
                    "formatted_response": getattr(state, "formatted_response", None),
                    "suggestions": suggestions,
                    "visited_nodes": state.visited_nodes,
                    "detected_intent": getattr(state.detected_intent, "value", state.detected_intent),
                    "session_id": session_id
                }))

            except Exception as e:
                log.exception("WS agent error")
                await ws.send_text(json.dumps({
                    "type": "error",
                    "message": str(e)
                }))

    except WebSocketDisconnect:
        log.info(f"WebSocket disconnected: {session_id}")

    except Exception as e:
        log.exception("WebSocket fatal error")
        try:
            await ws.close(code=1000)
        except:
            pass
