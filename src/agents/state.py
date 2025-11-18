from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from src.agents.intents import UserIntent

class ChatState(BaseModel):
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    user_message: str

    guardrail_passed: bool = True
    guardrail_reason: Optional[str] = None
    guardrail_category: Optional[str] = None

    detected_intent: Optional[UserIntent] = None
    intent_confidence: Optional[float] = None

    title: Optional[str] = None
    author: Optional[str] = None
    category: Optional[str] = None
    description: Optional[str] = None
    user_id: Optional[str] = None
    book_id: Optional[str] = None
    out_of_scope: bool = False
    retry_count: Optional[int] = 0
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
    missing_fields: List[str] = Field(default_factory=list)
    rephrased_query: Optional[str] = None
    clarification_count: int = 0

    user_feedback: Optional[str] = None
    feedback_comment: Optional[str] = None
    correction_intent: Optional[str] = None

    selected_tools: List[str] = Field(default_factory=list)

    sql_results: Optional[Dict[str, Any]] = None
    image_urls: List[str] = Field(default_factory=list)

    vector_search_results: Optional[List[Dict[str, Any]]] = None
    search_confidence: Optional[float] = None

    formatted_response: Optional[Dict[str, Any]] = None
    response_format_valid: bool = False
    format_retry_count: int = 0

    output_validated: bool = False
    output_validation_reason: Optional[str] = None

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