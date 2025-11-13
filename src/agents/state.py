# src/agents/state.py
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


class ChatState(BaseModel):
    # request data
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    user_message: str

    # extraction results
    detected_intent: Optional[str] = None
    title: Optional[str] = None
    author: Optional[str] = None
    category: Optional[str] = None
    description: Optional[str] = None
    reader_id: Optional[str] = None

    # domain outputs
    availability_result: Optional[Dict[str, Any]] = None
    due_date_result: Optional[Dict[str, Any]] = None
    search_results: Optional[List[Dict[str, Any]]] = None
    schema_results: Optional[List[Dict[str, Any]]] = None

    # final answer
    answer: Optional[str] = None

    # infra / runtime inputs
    user_role: Optional[str] = None
    copies_count: Optional[int] = None

    # runtime / engine metadata (added so engine / router can safely set/read them)
    active_node: Optional[str] = None
    visited_nodes: List[str] = Field(default_factory=list)
    logs: List[Dict[str, Any]] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True
        extra = "allow"
