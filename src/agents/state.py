from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from src.agents.intents import UserIntent

class ChatState(BaseModel):
    # User Context
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    user_message: str

    # Input Guardrails
    guardrail_passed: bool = True
    guardrail_reason: Optional[str] = None
    guardrail_category: Optional[str] = None

    # Intent Detection (from Input Guardrails)
    detected_intent: Optional[UserIntent] = None
    intent_confidence: Optional[float] = None
    
    # Extracted Entities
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

    # Clarifier Node
    needs_clarification: bool = False
    clarify_prompts: List[str] = Field(default_factory=list)
    rephrased_query: Optional[str] = None
    clarification_count: int = 0  # Track how many times we've asked for clarification

    # User Feedback
    user_feedback: Optional[str] = None  # "positive", "negative", "correction"
    feedback_comment: Optional[str] = None  # Free-text feedback
    correction_intent: Optional[str] = None  # If user corrects, what they meant

    # Tool Executor Node
    selected_tools: List[str] = Field(default_factory=list)
    
    # SQL Query Node
    sql_results: Optional[Dict[str, Any]] = None
    image_urls: List[str] = Field(default_factory=list)
    
    # Vector Search Node
    vector_search_results: Optional[List[Dict[str, Any]]] = None
    search_confidence: Optional[float] = None

    # Output Formatter Node
    formatted_response: Optional[Dict[str, Any]] = None
    response_format_valid: bool = False
    format_retry_count: int = 0
    
    # Output Guardrails Node
    output_validated: bool = False
    output_validation_reason: Optional[str] = None

    # Final Output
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
