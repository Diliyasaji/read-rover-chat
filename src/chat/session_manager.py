import time
import uuid
import threading
from typing import Optional, Dict, Any, List
from src.core.logger import get_logger

log = get_logger(__name__)

def generate_session_id() -> str:
    """Generate a unique session ID (UUID4)."""
    return str(uuid.uuid4())

class SessionManager:
    """
    Lightweight in-memory chat session store.

    Works with tool-calling mode:
    - Stores entire conversation history per session
    - Allows LLM to use prior turns for follow-up questions
    - Thread-safe for FastAPI (async endpoints use same object)
    """

    def __init__(
        self,
        expiry_seconds: int = 60 * 60 * 3,
        max_messages: int = 50    
    ):
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.expiry_seconds = expiry_seconds
        self.max_messages = max_messages
        self._lock = threading.Lock()

    def create_session(self, user_id: Optional[str] = None) -> str:
        sid = generate_session_id()

        with self._lock:
            self.sessions[sid] = {
                "created": time.time(),
                "updated": time.time(),
                "user_id": user_id,
                "messages": []  
            }

        log.debug(f"[Session] Created new session: {sid} (user={user_id})")
        return sid

    def ensure_session(self, session_id: Optional[str], user_id: Optional[str] = None) -> str:
        """
        Guarantees a valid session_id.
        - Creates new if missing or invalid.
        """
        if not session_id:
            return self.create_session(user_id)

        with self._lock:
            if session_id not in self.sessions:
                log.warning(f"[Session] Missing session {session_id}, creating new one")
                return self.create_session(user_id)

        return session_id

    def append_message(self, session_id: str, role: str, content: str) -> bool:
        """
        Store one message:
        - role: 'user', 'assistant', or 'tool'
        - content: str
        """
        with self._lock:
            s = self.sessions.get(session_id)
            if not s:
                log.warning(f"[Session] append_message: session not found: {session_id}")
                return False

            s["messages"].append({
                "role": role,
                "content": content,
                "timestamp": time.time(),
            })

            if len(s["messages"]) > self.max_messages:
                overflow = len(s["messages"]) - self.max_messages
                log.info(f"[Session] Trimming {overflow} old messages for {session_id}")
                s["messages"] = s["messages"][overflow:]

            s["updated"] = time.time()

        return True

    def get_messages(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            s = self.sessions.get(session_id)
            return list(s["messages"]) if s else []

    def get_llm_ready_messages(self, session_id: str) -> List[Dict[str, str]]:
        """
        Format messages for LLM chat:
        - Converts stored timestamps away
        - Preserves role & content
        """
        msgs = self.get_messages(session_id)
        return [
            {"role": m["role"], "content": m["content"]}
            for m in msgs
        ]

    def cleanup_expired(self):
        """
        Remove sessions older than expiry_seconds.
        Should be called from a background task (optional).
        """
        now = time.time()

        with self._lock:
            expired = [
                sid for sid, s in self.sessions.items()
                if now - s["updated"] > self.expiry_seconds
            ]

            for sid in expired:
                log.info(f"[Session] Expired session removed: {sid}")
                self.sessions.pop(sid, None)

    def delete_session(self, session_id: str):
        """
        Explicitly delete a session (e.g., logout).
        """
        with self._lock:
            return self.sessions.pop(session_id, None)
