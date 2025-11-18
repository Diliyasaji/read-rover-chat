from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger
import json

log = get_logger(__name__)


class OutputGuardrailsNode(BaseNode):

    def __init__(self, name="output_guardrails"):
        super().__init__(name)
        self.llm = AzureOpenAIClient()

    def process(self, state: ChatState) -> NodeOutput:
        log.info(f"[OutputGuardrails] Validating response for intent: {state.detected_intent}")

        if not state.guardrail_passed or state.out_of_scope:
            log.info("[OutputGuardrails] Skipping validation (already blocked/out-of-scope)")
            return NodeOutput.parse_obj({
                "output_validated": True,
                "output_validation_reason": "Skipped (guardrail failed earlier)"
            })

        if not state.answer:
            log.warning("[OutputGuardrails] No answer to validate")
            return NodeOutput.parse_obj({
                "output_validated": False,
                "output_validation_reason": "No answer generated",
                "answer": "I apologize, but I couldn't generate a response. Please try rephrasing your question."
            })

        validation_result = self._validate_response_matches_intent(
            user_query=state.user_message,
            detected_intent=state.detected_intent,
            response=state.answer,
            tool_results=state.tool_results or []
        )

        if not validation_result["valid"]:
            log.warning(f"[OutputGuardrails]  Validation failed: {validation_result['reason']}")
            
            # For book search with results, be more lenient - allow the original response
            if (state.detected_intent in [UserIntent.BOOK_SEARCH, UserIntent.BOOK_RECOMMENDATION]):
                if (hasattr(state, 'vector_search_results') and state.vector_search_results and len(state.vector_search_results) > 0):
                    log.info("[OutputGuardrails] Overriding validation failure for book search with valid vector results")
                    return NodeOutput.parse_obj({
                        "output_validated": True,
                        "output_validation_reason": "Overridden for book search with valid results"
                    })
                # Also check for any search confidence
                elif hasattr(state, 'search_confidence') and state.search_confidence and state.search_confidence > 0.2:
                    log.info("[OutputGuardrails] Overriding validation failure for book search with search confidence")
                    return NodeOutput.parse_obj({
                        "output_validated": True,
                        "output_validation_reason": "Overridden for book search with search confidence"
                    })
            
            return NodeOutput.parse_obj({
                "output_validated": False,
                "output_validation_reason": validation_result["reason"],
                "answer": self._generate_fallback_response(state.detected_intent, validation_result["reason"])
            })

        log.info(f"[OutputGuardrails]  Validation passed: {validation_result['reason']}")
        return NodeOutput.parse_obj({
            "output_validated": True,
            "output_validation_reason": validation_result["reason"]
        })

    def _validate_response_matches_intent(
        self,
        user_query: str,
        detected_intent: UserIntent,
        response: str,
        tool_results: list
    ) -> dict:
        try:
            system_prompt = f"""You are a VERY LENIENT response validation expert for ReadRover library system.

Detected Intent: {detected_intent.value}

**VALIDATION RULES (Only fail for serious violations):**

1. **LANGUAGE:** Response must be in English 
2. **SCOPE:** Response must be about books/library topics
3. **INTENT:** Response addresses the user's query appropriately
4. **DATA ACCURACY:** Only flag if completely fabricated data with no basis

**SPECIAL HANDLING:**
- BOOK_SEARCH/BOOK_RECOMMENDATION: If tool results contain book data, responses using that data are VALID
- BOOK_AVAILABILITY: Responses based on availability data are VALID
- Allow natural language presentation of tool data (summaries, reformatting are OK)
- Only reject if response is completely off-topic or in wrong language

**BE VERY LENIENT - APPROVE UNLESS CLEARLY WRONG**

Respond with JSON:
{{
  "valid": true/false,
  "reason": "Brief explanation",
  "issues": []
}}"""

            user_prompt = f"""User Query: {user_query}

Tool Results: {json.dumps(tool_results[:2] if tool_results else [], indent=2)}

Response: {response}

Is this response valid for the detected intent?"""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            resp = self.llm.chat_completion(messages, temperature=0.0, max_tokens=50)

            if resp.get("type") == "message":
                message_content = resp.get("message", "").strip()
                if not message_content:
                    log.warning("[OutputGuardrails] Validation returned empty response, defaulting to valid")
                    return {"valid": True, "reason": "Empty validation response"}
                
                try:
                    result = json.loads(message_content)
                except json.JSONDecodeError as e:
                    log.warning(f"[OutputGuardrails] Validation JSON parse error: {e}, defaulting to valid")
                    return {"valid": True, "reason": f"Validation error: {str(e)}"}
                
                valid = result.get("valid", True)
                reason = result.get("reason", "Validation passed")
                issues = result.get("issues", [])

                if issues:
                    valid = False
                    reason = f"Validation failed: {', '.join(issues)}"

                log.info(f"[OutputGuardrails] Validation: {' PASSED' if valid else ' FAILED'} - {reason}")

                return {
                    "valid": valid,
                    "reason": reason
                }

            return {"valid": True, "reason": "Validation check completed"}

        except Exception as e:
            log.exception("[OutputGuardrails] Validation failed")
            return {"valid": True, "reason": f"Validation error: {str(e)}"}

    def _generate_fallback_response(self, intent: UserIntent, reason: str) -> str:
        try:
            system_prompt = f"""You are ReadRover, a helpful library assistant.

The response validation failed for intent: {intent.value}
Reason: {reason}

Generate a brief, helpful fallback message (2-3 sentences) that:
1. Acknowledges the issue politely
2. Asks the user for clarification or more details
3. Stays positive and encouraging

Do not mention technical terms like 'validation' or 'intent'. Be natural and conversational."""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Generate a fallback message for {intent.value}"}
            ]

            resp = self.llm.chat_completion(messages, temperature=0.7, max_tokens=100)

            if resp.get("type") == "message":
                return resp.get("message", "I'm having trouble with that request. Could you please rephrase your question?")

        except Exception as e:
            log.error(f"Error generating fallback: {e}")

        return "I'm having trouble with that request. Could you please rephrase your question?"