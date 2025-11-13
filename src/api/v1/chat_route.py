from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from core.logger import get_logger
from adapters.sql_client import SQLClient
from adapters.vector_client import VectorClient
from adapters.azure_openai import AzureOpenAIClient
from rag.pipeline import Pipeline
from agents.engine import Engine, Edge
from agents.graph_config import GRAPH_CONFIG
from agents.predicates import pred_availability, pred_due, pred_search
from agents.nodes.router import RouterNode
from agents.nodes.clarifier import ClarifierNode
from agents.nodes.search import SearchNode
from agents.nodes.availability import AvailabilityNode
from agents.nodes.due_date import DueDateNode
from agents.nodes.schema_builder import SchemaBuilderNode
from agents.nodes.synthesizer import SynthesizerNode
from agents.state import ChatState
from chat.session_manager import SessionManager

log = get_logger(__name__)
router = APIRouter()

# Singletons
_sql = SQLClient()
_vector = VectorClient()
_llm = AzureOpenAIClient()
_pipeline = Pipeline(sql_client=_sql, vector_client=_vector, azure_client=_llm)
_session_mgr = SessionManager()


def get_user_role(x_user_role: Optional[str] = Header(None)):
    """Default user role to USER."""
    return x_user_role or "USER"


# -----------------------------
# Request/Response Models
# -----------------------------
class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    user_message: str = Field(..., min_length=1)
    title: Optional[str] = None
    author: Optional[str] = None
    category: Optional[str] = None
    reader_id: Optional[str] = None
    copies_count: Optional[int] = None


class ChatResponse(BaseModel):
    answer: Optional[str]
    session_id: Optional[str]
    debug: Optional[Dict[str, Any]] = None


# -----------------------------
# Build the Engine Graph
# -----------------------------
def _build_engine():
    nodes = {
        "router": RouterNode(),
        "clarifier": ClarifierNode(),
        "search": SearchNode(pipeline=_pipeline),
        "availability": AvailabilityNode(sql_client=_sql),
        "due_date": DueDateNode(sql_client=_sql),
        "schema_builder": SchemaBuilderNode(),
        "synthesizer": SynthesizerNode(llm_client=_llm),
    }

    pred_map = {
        "pred_availability": pred_availability,
        "pred_due": pred_due,
        "pred_search": pred_search,
    }

    graph = {}

    for src, edges in GRAPH_CONFIG["edges"].items():
        graph[src] = []
        for e in edges:
            pred_name = e.get("pred")
            predicate = pred_map.get(pred_name) if pred_name else None
            graph[src].append(Edge(dst=e["to"], predicate=predicate))

    entry = GRAPH_CONFIG["entry"]
    return Engine(nodes=nodes, graph=graph, entry=entry)


_ENGINE = _build_engine()


# -----------------------------
# Chat API Endpoint
# -----------------------------
@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, x_user_role: str = Depends(get_user_role)):
    """Main chat API that flows through the agent engine."""
    sid = req.session_id or _session_mgr.create_session(user_id=req.user_id)
    _session_mgr.append_message(sid, "user", req.user_message)

    # Initial chat state
    state = ChatState(
        session_id=sid,
        user_id=req.user_id,
        user_message=req.user_message,
        title=req.title,
        author=req.author,
        category=req.category,
        reader_id=req.reader_id,
        copies_count=req.copies_count,
        user_role=x_user_role
    )

    # Run graph engine
    try:
        final_state = _ENGINE.run(state)
    except Exception as e:
        log.exception("Engine run failed: %s", e)
        raise HTTPException(status_code=500, detail="internal error")

    # Final answer fallback logic
    answer = final_state.answer

    if not answer:
        av = final_state.availability_result
        if av and av.get("available_count") is not None:
            answer = f"{av.get('available_count')} copies available (source={av.get('source')})"

        elif final_state.due_date_result and final_state.due_date_result.get("due_date"):
            answer = f"Due date: {final_state.due_date_result.get('due_date')}"

    # Store assistant message
    if answer:
        _session_mgr.append_message(sid, "assistant", answer)

    return ChatResponse(
        answer=answer,
        session_id=sid,
        debug={
            "detected_intent": final_state.detected_intent,
            "active_node": final_state.active_node,
            "availability_result": final_state.availability_result,
            "due_date_result": final_state.due_date_result,
            "search_results": final_state.search_results,
        }
    )
