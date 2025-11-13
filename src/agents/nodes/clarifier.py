# src/agents/nodes/clarifier.py
from agents.engine import BaseNode, NodeOutput
from agents.state import ChatState
from core.logger import get_logger

log = get_logger(__name__)

REQUIRED = {
    "BOOK_RECOMMENDATION": ["category?", "description?"],
    "BOOK_AVAILABILITY": ["title"],
    "DUE_DATE": ["title?","reader_id?"],
    "COPY_COUNT": ["title"]
}

class ClarifierNode(BaseNode):
    def __init__(self, name: str = "clarifier"):
        super().__init__(name)

    def process(self, state: ChatState) -> NodeOutput:
        intent = state.detected_intent
        if not intent:
            return NodeOutput()
        reqs = REQUIRED.get(intent, [])
        prompts = []
        for r in reqs:
            optional = r.endswith("?")
            key = r.rstrip("?")
            val = getattr(state, key, None)
            if not val and not optional:
                prompts.append(f"Please provide the {key.replace('_',' ')}.")
        if prompts:
            log.debug("Clarifier needs clarification: %s", prompts)
            return NodeOutput.parse_obj({"needs_clarification": True, "clarify_prompts": prompts})
        return NodeOutput.parse_obj({"needs_clarification": False})
