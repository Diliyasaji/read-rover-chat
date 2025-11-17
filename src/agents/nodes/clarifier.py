from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.core.logger import get_logger

log = get_logger(__name__)

REQUIRED = {
    "BOOK_RECOMMENDATION": ["category?", "description?"],
    "BOOK_AVAILABILITY": ["title"],
    "DUE_DATE": ["title?", "reader_id?"],
    "COPY_COUNT": ["title"]
}


class ClarifierNode(BaseNode):
    def __init__(self, name="clarifier"):
        super().__init__(name)

    def process(self, state: ChatState) -> NodeOutput:
        intent = state.detected_intent

        if intent == "OUT_OF_SCOPE":
            return NodeOutput.parse_obj({
                "needs_clarification": False,
                "clarify_prompts": []
            })

        if intent == "DOCUMENTATION_QUERY":
            return NodeOutput.parse_obj({
                "needs_clarification": False,
                "clarify_prompts": []
            })

        reqs = REQUIRED.get(intent, [])
        prompts = []

        for req in reqs:
            optional = req.endswith("?")
            field = req.rstrip("?")

            value = getattr(state, field, None)
            if not value and not optional:
                prompts.append(f"Please provide the {field.replace('_', ' ')}.")

        if prompts:
            # Increase retry count
            new_retry = (state.retry_count or 0) + 1

            log.info(f"[Clarifier] Retry {new_retry} → Missing fields {prompts}")

            return NodeOutput.parse_obj({
                "needs_clarification": True,
                "clarify_prompts": prompts,
                "retry_count": new_retry
            })
        return NodeOutput.parse_obj({
            "needs_clarification": False,
            "clarify_prompts": [],
            "retry_count": state.retry_count or 0
        })

