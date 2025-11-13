# src/core/models.py
from __future__ import annotations
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime

# -------------------------
# Intent Enum
# -------------------------
class Intent(str, Enum):
    BOOK_RECOMMENDATION = "BOOK_RECOMMENDATION"
    BOOK_AVAILABILITY = "BOOK_AVAILABILITY"
    DUE_DATE = "DUE_DATE"
    COPY_COUNT = "COPY_COUNT"
    GENERAL_QUERY = "GENERAL_QUERY"
    UNKNOWN = "UNKNOWN"

# -------------------------
# HTTP / API models
# -------------------------
class ChatRequestModel(BaseModel):
    """
    Model for incoming chat API requests.
    Keep in sync with src/api/v1/chat_route.ChatRequest (or import from here).
    """
    session_id: Optional[str] = Field(None, description="Optional session id (server will create if missing)")
    user_id: Optional[str] = Field(None, description="Optional user id")
    user_message: str = Field(..., min_length=1, description="User message / chat text")
    title: Optional[str] = Field(None, description="Book title (optional)")
    author: Optional[str] = Field(None, description="Book author (optional)")
    category: Optional[str] = Field(None, description="Book category/genre (optional)")
    reader_id: Optional[str] = Field(None, description="Reader id used for due-date/loans queries")
    copies_count: Optional[int] = Field(None, description="Frontend-provided copies count (admin-only)")

class ChatResponseModel(BaseModel):
    answer: Optional[str] = Field(None, description="Final assistant answer text")
    session_id: Optional[str] = Field(None, description="Session id for conversation")
    debug: Optional[Dict[str, Any]] = Field(None, description="Optional debug information")

# -------------------------
# Domain models
# -------------------------
class Book(BaseModel):
    id: Optional[int] = None
    title: Optional[str] = None
    author: Optional[str] = None
    description: Optional[str] = None
    category: Optional[str] = None
    isbn: Optional[str] = None
    is_active: Optional[bool] = None
    created_date: Optional[datetime] = None
    updated_date: Optional[datetime] = None
    # additional fields as needed

class AvailabilityResult(BaseModel):
    found: bool = Field(False, description="Whether the book was found")
    available_count: Optional[int] = Field(None, description="Number of available copies")
    total_copies: Optional[int] = Field(None, description="Total copies (available + checked out)")
    source: Optional[str] = Field(None, description="Source of count: 'sql' or 'frontend'")
    error: Optional[str] = Field(None, description="Error message if any")

class DueDateResult(BaseModel):
    found: bool = Field(False)
    due_date: Optional[datetime] = None
    loan_id: Optional[int] = None
    book_id: Optional[int] = None
    user_id: Optional[int] = None
    loans: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None

class Loan(BaseModel):
    loan_id: Optional[int] = None
    user_id: Optional[int] = None
    book_id: Optional[int] = None
    book_availability_id: Optional[int] = None
    due_date: Optional[datetime] = None
    loaned_date: Optional[datetime] = None
    status_id: Optional[int] = None
    is_active: Optional[bool] = None

# -------------------------
# Utility conversion helpers (optional)
# -------------------------
def availability_from_dict(d: Dict[str, Any]) -> AvailabilityResult:
    """
    Normalizes dict-like SQL / node outputs into AvailabilityResult.
    """
    if not d:
        return AvailabilityResult(found=False)
    return AvailabilityResult(
        found=bool(d.get("found", True)),
        available_count=d.get("available_count") if d.get("available_count") is not None else None,
        total_copies=d.get("total_copies") if d.get("total_copies") is not None else None,
        source=d.get("source"),
        error=d.get("error")
    )

def due_date_from_dict(d: Dict[str, Any]) -> DueDateResult:
    if not d:
        return DueDateResult(found=False)
    return DueDateResult(
        found=bool(d.get("found", True)),
        due_date=d.get("due_date"),
        loan_id=d.get("Id") or d.get("loan_id"),
        book_id=d.get("BookId") or d.get("book_id"),
        user_id=d.get("UserId") or d.get("user_id"),
        loans=d.get("loans"),
        error=d.get("error")
    )
