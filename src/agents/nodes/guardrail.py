"""Guardrail node: Content moderation gate for all user queries."""
from src.adapters.azure_openai import check_guardrail
from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.core.logger import get_logger

logger = get_logger(__name__)


class GuardrailNode(BaseNode):
    """Guardrail node: Checks if query passes content moderation before processing."""
    
    def __init__(self):
        super().__init__("guardrail")
    
    def process(self, state: ChatState) -> NodeOutput:
        """
        Evaluate the user message against content moderation guidelines.
        
        Returns:
            NodeOutput with guardrail_passed, guardrail_reason, guardrail_category
        """
        try:
            logger.info(f"🛡️ Guardrail check for: {state.user_message[:100]}")
            
            # Get conversation history for context-aware moderation
            chat_history = state.conversation_history or []
            
            # Check guardrail
            result = check_guardrail(state.user_message, chat_history)
            
            passed = result.get("passed", True)
            reason = result.get("reason", "No reason provided")
            category = result.get("category", "unknown")
            
            if not passed:
                logger.warning(f"❌ Query blocked by guardrail: {reason} (category: {category})")
            else:
                logger.info(f"✅ Query passed guardrail (category: {category})")
            
            return NodeOutput(
                guardrail_passed=passed,
                guardrail_reason=reason,
                guardrail_category=category,
                answer=f"I apologize, but I cannot process this request. Reason: {reason}" if not passed else None
            )
        
        except Exception as e:
            logger.error(f"Guardrail check failed: {e}")
            # Fail open: allow the query to proceed (log the error for monitoring)
            return NodeOutput(
                guardrail_passed=True,
                guardrail_reason=f"Guardrail error (proceeding anyway): {str(e)}",
                guardrail_category="error"
            )
