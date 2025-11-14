# src/core/chat_session.py
from typing import Dict, List
from dataclasses import dataclass, field
import uuid
import time

@dataclass
class ChatMessage:
    """Represents a single chat message"""
    role: str  # "user" or "assistant"
    content: str
    timestamp: float = field(default_factory=time.time)

class ChatSession:
    """Manages chat history for a single conversation session"""
    
    def __init__(self, session_id: str = None, max_history: int = 20):
        self.session_id = session_id or str(uuid.uuid4())
        self.max_history = max_history
        self.messages: List[ChatMessage] = []
        self.created_at = time.time()
        self.last_activity = time.time()
    
    def add_message(self, role: str, content: str) -> None:
        """Add a message to the chat history"""
        message = ChatMessage(role=role, content=content)
        self.messages.append(message)
        
        # Keep only the most recent messages
        if len(self.messages) > self.max_history:
            self.messages = self.messages[-self.max_history:]
        
        self.last_activity = time.time()
    
    def get_history_for_llm(self, max_exchanges: int = 3) -> List[Dict]:
        """Get recent chat history formatted for LLM context"""
        # Get last N exchanges (user + assistant pairs)
        recent_messages = self.messages[-(max_exchanges * 2):]
        
        return [
            {"role": msg.role, "content": msg.content} 
            for msg in recent_messages
        ]
    
    def get_full_history(self) -> List[ChatMessage]:
        """Get complete chat history"""
        return self.messages.copy()
    
    def is_expired(self, timeout_hours: float = 24) -> bool:
        """Check if session is expired based on last activity"""
        return (time.time() - self.last_activity) > (timeout_hours * 3600)

class ChatSessionManager:
    """Manages multiple chat sessions"""
    
    def __init__(self):
        self.sessions: Dict[str, ChatSession] = {}
    
    def get_or_create_session(self, session_id: str = None) -> ChatSession:
        """Get existing session or create new one"""
        if session_id and session_id in self.sessions:
            session = self.sessions[session_id]
            if not session.is_expired():
                return session
            else:
                # Remove expired session
                del self.sessions[session_id]
        
        # Create new session
        session = ChatSession(session_id)
        self.sessions[session.session_id] = session
        return session
    
    def cleanup_expired_sessions(self) -> int:
        """Remove expired sessions, return count removed"""
        expired_ids = [
            sid for sid, session in self.sessions.items() 
            if session.is_expired()
        ]
        
        for sid in expired_ids:
            del self.sessions[sid]
        
        # Also cleanup sessions with excessive memory usage
        large_sessions = [
            sid for sid, session in self.sessions.items()
            if len(session.messages) > session.max_history * 2  # Safety check
        ]
        
        for sid in large_sessions:
            self.sessions[sid].messages = self.sessions[sid].messages[-self.sessions[sid].max_history:]
        
        return len(expired_ids)
    
    def get_session_count(self) -> int:
        """Get total number of active sessions"""
        return len(self.sessions)

# Global session manager instance
session_manager = ChatSessionManager()