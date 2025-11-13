# src/agents/nodes/due_date.py
from agents.engine import BaseNode, NodeOutput
from agents.state import ChatState
from core.logger import get_logger

log = get_logger(__name__)

class DueDateNode(BaseNode):
    def __init__(self, sql_client, name: str = "due_date"):
        super().__init__(name)
        self.sql = sql_client

    def process(self, state: ChatState) -> NodeOutput:
        title = state.title
        reader = state.reader_id
        try:
            if reader and title:
                row = self.sql.get_due_date_for_reader_title(reader_id=reader, title=title)
                return NodeOutput.parse_obj({"due_date_result": row or {}})
            if reader:
                loans = self.sql.get_active_loans_for_reader(reader)
                return NodeOutput.parse_obj({"due_date_result": {"loans": loans}})
            if title:
                row = self.sql.get_due_date_by_title(title)
                return NodeOutput.parse_obj({"due_date_result": row or {}})
            return NodeOutput.parse_obj({"due_date_result": {}})
        except Exception as e:
            log.exception("DueDateNode failed: %s", e)
            return NodeOutput.parse_obj({"due_date_result": {"error": str(e)}})
