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


@router.websocket("/chat/ws")
async def chat_ws(ws: WebSocket):
    await ws.accept()
    log.info("WebSocket client connected")

    try:
        while True:
            msg = await ws.receive_text()
            log.info(f"WS message: {msg}")

            state = ChatState(
                user_message=msg,
                conversation_history=[],
            )

            state = engine.run(state)

            await ws.send_json({
                "answer": state.answer,
                "tool_results": state.tool_results,
                "visited_nodes": state.visited_nodes,
            })

    except WebSocketDisconnect:
        log.info("WebSocket disconnected")
    except Exception as e:
        log.exception("WS error")
        await ws.send_json({"error": str(e)})
