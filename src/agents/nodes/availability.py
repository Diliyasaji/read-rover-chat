# src/agents/nodes/availability.py
from agents.engine import BaseNode, NodeOutput
from agents.state import ChatState
from core.logger import get_logger

log = get_logger(__name__)

class AvailabilityNode(BaseNode):
    def __init__(self, sql_client, name: str = "availability"):
        super().__init__(name)
        self.sql = sql_client

    def process(self, state: ChatState) -> NodeOutput:
        title = state.title
        if not title:
            return NodeOutput.parse_obj({"availability_result": {"found": False, "error": "title required"}})
        # admin override
        if state.copies_count is not None and (state.user_role or "").upper() == "ADMIN":
            try:
                cnt = int(state.copies_count)
                return NodeOutput.parse_obj({"availability_result": {"found": True, "available_count": cnt, "source": "frontend"}})
            except Exception:
                return NodeOutput.parse_obj({"availability_result": {"found": False, "error": "invalid copies_count"}})
        # fetch from SQL
        try:
            cnt = self.sql.get_available_copies_by_title(title)
            return NodeOutput.parse_obj({"availability_result": {"found": True, "available_count": cnt, "source": "sql"}})
        except Exception as e:
            log.exception("AvailabilityNode SQL failed: %s", e)
            return NodeOutput.parse_obj({"availability_result": {"found": False, "error": str(e)}})
