from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent, get_tools_for_intent
from src.core.logger import get_logger

log = get_logger(__name__)


class ToolExecutorNode(BaseNode):

    def __init__(self, name="tool_executor"):
        super().__init__(name)

    def process(self, state: ChatState) -> NodeOutput:
        log.info(f"[ToolExecutor] Selecting tools for intent: {state.detected_intent}")

        if state.out_of_scope or not state.guardrail_passed:
            log.info("[ToolExecutor] Skipping tool selection (out-of-scope/blocked)")
            return NodeOutput.parse_obj({"selected_tools": []})

        if state.needs_clarification:
            log.info("[ToolExecutor] Skipping tool selection (needs clarification)")
            return NodeOutput.parse_obj({"selected_tools": []})

        tools = self._select_tools_for_intent(state)

        log.info(f"[ToolExecutor] Selected tools: {tools}")

        return NodeOutput.parse_obj({"selected_tools": tools})

    def _select_tools_for_intent(self, state: ChatState) -> list[str]:
        intent = state.detected_intent

        if intent in [UserIntent.GREETING, UserIntent.SYSTEM_HELP, UserIntent.OUT_OF_SCOPE]:
            return []

        default_tools = get_tools_for_intent(intent)

        selected_tools = []

        if intent == UserIntent.BOOK_RECOMMENDATION:
            selected_tools.append("vector_search")

        elif intent == UserIntent.BOOK_SEARCH:
            selected_tools.append("vector_search")

        elif intent == UserIntent.BOOK_AVAILABILITY:
            selected_tools.append("vector_search")
            if state.title:
                selected_tools.append("sql_get_availability")

        elif intent == UserIntent.COPY_COUNT:
            log.info(f"[ToolExecutor] COPY_COUNT - title: '{state.title}', rephrased_query: '{state.rephrased_query}'")
            if state.title:
                selected_tools.append("sql_get_copy_count")
                log.info(f"[ToolExecutor] Using SQL tool for title: {state.title}")
            else:
                selected_tools.append("vector_search")
                log.info("[ToolExecutor] No title found, using vector search")

        elif intent == UserIntent.DUE_DATE:
            selected_tools.append("sql_get_due_date")

        elif intent == UserIntent.LOAN_HISTORY:
            if state.reader_id:
                selected_tools.append("sql_get_active_loans")

        elif intent == UserIntent.RENEW_BOOK:
            if state.reader_id and state.title:
                selected_tools.append("sql_renew_book")

        elif intent in [UserIntent.DOCUMENTATION_QUERY, UserIntent.LIBRARY_POLICY]:
            selected_tools.append("vector_search")

        elif intent == UserIntent.GENERAL_QUERY:
            # Check if this is a conversation history query
            query_lower = state.user_message.lower() if state.user_message else ""
            if any(phrase in query_lower for phrase in ["what did i", "what was", "earlier", "before", "previous", "last time", "my question"]):
                # No tools needed - use conversation history directly
                selected_tools = []
            else:
                selected_tools.append("vector_search")

        seen = set()
        unique_tools = []
        for tool in selected_tools:
            if tool not in seen:
                seen.add(tool)
                unique_tools.append(tool)

        return unique_tools if unique_tools else default_tools

    def get_tool_execution_order(self, tools: list[str]) -> list[str]:
        sql_tools = [t for t in tools if t.startswith("sql_")]
        vector_tools = [t for t in tools if t == "vector_search"]
        other_tools = [t for t in tools if not (t.startswith("sql_") or t == "vector_search")]

        return sql_tools + vector_tools + other_tools