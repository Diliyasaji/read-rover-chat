# src/agents/nodes/synthesizer.py
from agents.engine import BaseNode, NodeOutput
from agents.state import ChatState
from adapters.azure_openai import AzureOpenAIClient
from core.logger import get_logger

log = get_logger(__name__)

class SynthesizerNode(BaseNode):
    def __init__(self, llm_client: AzureOpenAIClient, name: str = "synthesizer"):
        super().__init__(name)
        self.client = llm_client

    def _compose(self, state: ChatState) -> str:
        parts = ["You are a helpful library assistant."]
        parts.append(f"User message: {state.user_message}")
        parts.append(f"Intent: {state.detected_intent}")

        if state.availability_result:
            parts.append(f"Availability: {state.availability_result}")

        if state.due_date_result:
            parts.append(f"Due date: {state.due_date_result}")

        if state.schema_results:
            parts.append("Top matches:")
            for s in state.schema_results[:5]:
                snippet = (s.get("text") or "")[:220]
                parts.append(f"- {s.get('title')}: {snippet}")

        parts.append("Answer concisely. If unsure, ask a clarifying question.")
        return "\n\n".join(parts)

    def process(self, state: ChatState) -> NodeOutput:
        prompt = self._compose(state)

        try:
            # ✔ Fix: Azure client now supports max_tokens
            ans = self.client.chat(prompt=prompt, max_tokens=400)
            return NodeOutput.parse_obj({"answer": ans})

        except Exception as e:
            log.exception("SynthesizerNode LLM failed: %s", e)
            return NodeOutput.parse_obj({"answer": None, "synthesis_error": str(e)})
