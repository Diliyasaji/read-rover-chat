# src/chat/session_manager.py
from typing import Optional, Dict, Any, List
import time
import uuid
from core.logger import get_logger

log = get_logger(__name__)

class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def create_session(self, user_id: Optional[str] = None) -> str:
        sid = str(uuid.uuid4())
        self.sessions[sid] = {"created": time.time(), "updated": time.time(), "user_id": user_id, "messages": []}
        log.debug("Created session %s for user %s", sid, user_id)
        return sid

    def append_message(self, session_id: str, role: str, content: str):
        s = self.sessions.get(session_id)
        if not s:
            log.warning("append_message: session not found %s", session_id)
            return False
        s["messages"].append({"role": role, "content": content, "ts": time.time()})
        s["updated"] = time.time()
        return True

    def get_messages(self, session_id: str) -> List[Dict[str, Any]]:
        s = self.sessions.get(session_id)
        return s["messages"] if s else []

    def delete_session(self, session_id: str):
        return self.sessions.pop(session_id, None)
