"""Core data models for ReadRover Chat Service."""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class Document(BaseModel):
    """Represents a document in the vector database."""
    id: str
    content: str
    metadata: Dict[str, Any] = {}
    embedding: Optional[List[float]] = None


class Book(BaseModel):
    """Represents a book in the system."""
    book_id: str
    title: str
    author: Optional[str] = None
    isbn: Optional[str] = None
    category: Optional[str] = None
    description: Optional[str] = None
    availability: bool = True
    metadata: Dict[str, Any] = {}


class SearchResult(BaseModel):
    """Represents a search result from vector database."""
    id: str
    content: str
    metadata: Dict[str, Any]
    score: Optional[float] = None
    

class RAGContext(BaseModel):
    """Context retrieved for RAG pipeline."""
    documents: List[SearchResult] = []
    books: List[SearchResult] = []
    query: str
    
    
class ChatSession(BaseModel):
    """Represents a chat session."""
    session_id: str
    user_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_activity: datetime = Field(default_factory=datetime.utcnow)
    messages: List[Dict[str, Any]] = []


class SystemStatus(BaseModel):
    """System health status."""
    status: str = "healthy" 
    service: str = "readrover-chat-service"
    version: str = "1.0.0"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    components: Dict[str, Dict[str, Any]] = {}
