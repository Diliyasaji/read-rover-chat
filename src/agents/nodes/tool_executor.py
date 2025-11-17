"""
Tool Executor Node - Rohith's Assignment
Purpose: Smart tool selection based on detected intent
"""
from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent, get_tools_for_intent
from src.core.logger import get_logger

log = get_logger(__name__)


class ToolExecutorNode(BaseNode):
    """
    Intelligent tool router:
    1. Determine which tools to execute based on intent
    2. Return list of tools to execute (not execute them directly)
    3. Handle edge cases and tool dependencies
    """
    
    def __init__(self, name="tool_executor"):
        super().__init__(name)
    
    def process(self, state: ChatState) -> NodeOutput:
        """
        Select appropriate tools based on detected intent.
        
        Returns:
            NodeOutput with:
            - selected_tools: List[str] - Tool names to execute
        """
        log.info(f"[ToolExecutor] Selecting tools for intent: {state.detected_intent}")
        
        # Skip tool selection if out of scope or guardrail failed
        if state.out_of_scope or not state.guardrail_passed:
            log.info("[ToolExecutor] Skipping tool selection (out-of-scope/blocked)")
            return NodeOutput.parse_obj({"selected_tools": []})
        
        # Skip if needs clarification
        if state.needs_clarification:
            log.info("[ToolExecutor] Skipping tool selection (needs clarification)")
            return NodeOutput.parse_obj({"selected_tools": []})
        
        # Get tools for intent from mapping
        tools = self._select_tools_for_intent(state)
        
        log.info(f"[ToolExecutor] Selected tools: {tools}")
        
        return NodeOutput.parse_obj({"selected_tools": tools})
    
    def _select_tools_for_intent(self, state: ChatState) -> list[str]:
        """
        Determine which tools to execute based on intent and available data.
        
        Returns:
            List of tool names to execute
        """
        intent = state.detected_intent
        
        # Handle special cases first
        if intent in [UserIntent.GREETING, UserIntent.SYSTEM_HELP, UserIntent.OUT_OF_SCOPE]:
            # No tools needed for greetings or help
            return []
        
        # Get default tools for intent
        default_tools = get_tools_for_intent(intent)
        
        # Apply intelligent tool selection logic
        selected_tools = []
        
        if intent == UserIntent.BOOK_RECOMMENDATION:
            # Always use vector search for recommendations
            selected_tools.append("vector_search")
            
        elif intent == UserIntent.BOOK_SEARCH:
            # Use vector search for finding books
            selected_tools.append("vector_search")
            
        elif intent == UserIntent.BOOK_AVAILABILITY:
            # Use SQL to check availability
            if state.title:
                selected_tools.append("sql_get_availability")
            else:
                # Need to search for book first
                selected_tools.append("vector_search")
                
        elif intent == UserIntent.COPY_COUNT:
            # Use SQL to get copy count
            if state.title:
                selected_tools.append("sql_get_copy_count")
            else:
                selected_tools.append("vector_search")
                
        elif intent == UserIntent.DUE_DATE:
            # Use SQL to get due dates
            selected_tools.append("sql_get_due_date")
            
        elif intent == UserIntent.LOAN_HISTORY:
            # Use SQL to get loan history
            if state.reader_id:
                selected_tools.append("sql_get_active_loans")
                
        elif intent == UserIntent.RENEW_BOOK:
            # Use SQL to renew book
            if state.reader_id and state.title:
                selected_tools.append("sql_renew_book")
                
        elif intent in [UserIntent.DOCUMENTATION_QUERY, UserIntent.LIBRARY_POLICY]:
            # Use vector search for documentation
            selected_tools.append("vector_search")
            
        elif intent == UserIntent.GENERAL_QUERY:
            # Try vector search for general queries
            selected_tools.append("vector_search")
        
        # Remove duplicates while preserving order
        seen = set()
        unique_tools = []
        for tool in selected_tools:
            if tool not in seen:
                seen.add(tool)
                unique_tools.append(tool)
        
        return unique_tools if unique_tools else default_tools
    
    def get_tool_execution_order(self, tools: list[str]) -> list[str]:
        """
        Determine the execution order for tools (if there are dependencies).
        
        For now, SQL tools run before vector search (in case we need book details).
        """
        sql_tools = [t for t in tools if t.startswith("sql_")]
        vector_tools = [t for t in tools if t == "vector_search"]
        other_tools = [t for t in tools if not (t.startswith("sql_") or t == "vector_search")]
        
        # Order: SQL first, then vector search, then others
        return sql_tools + vector_tools + other_tools
