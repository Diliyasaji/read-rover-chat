from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

class ChatState(BaseModel):
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    user_message: str

    detected_intent: Optional[str] = None
    title: Optional[str] = None
    author: Optional[str] = None
    category: Optional[str] = None
    description: Optional[str] = None
    reader_id: Optional[str] = None
    book_id: Optional[str] = None            
    out_of_scope: bool = False
    retry_count: Optional[int] = 0
    # Guardrail fields
    guardrail_passed: bool = True
    guardrail_reason: Optional[str] = None
    guardrail_category: Optional[str] = None

    availability_result: Optional[Dict[str, Any]] = None
    due_date_result: Optional[Dict[str, Any]] = None
    search_results: Optional[List[Dict[str, Any]]] = None
    schema_results: Optional[List[Dict[str, Any]]] = None

    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)

    conversation_history: List[Dict[str, str]] = Field(default_factory=list)

    needs_clarification: bool = False
    clarify_prompts: List[str] = Field(default_factory=list)

    answer: Optional[str] = None
    answer_prompt: Optional[Any] = None
    sources: Optional[List[Any]] = None      

    user_role: Optional[str] = None
    copies_count: Optional[int] = None

    active_node: Optional[str] = None
    visited_nodes: List[str] = Field(default_factory=list)
    logs: List[Dict[str, Any]] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True
        extra = "allow"
