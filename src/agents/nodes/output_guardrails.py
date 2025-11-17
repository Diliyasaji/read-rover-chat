"""
Output Guardrails Node - Diliya's Assignment
Purpose: Validate that the response matches the detected intent
"""
from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger
import json

log = get_logger(__name__)


class OutputGuardrailsNode(BaseNode):
    """
    Final validation gate:
    1. Check if response matches the detected intent
    2. Verify response quality and relevance
    3. Ensure no hallucinations or off-topic content
    """
    
    def __init__(self, name="output_guardrails"):
        super().__init__(name)
        self.llm = AzureOpenAIClient()
    
    def process(self, state: ChatState) -> NodeOutput:
        """
        Validate the generated response against the detected intent.
        
        Returns:
            NodeOutput with:
            - output_validated: bool
            - output_validation_reason: str
            - answer: (modified if validation fails)
        """
        log.info(f"[OutputGuardrails] Validating response for intent: {state.detected_intent}")
        
        # Skip validation if already failed earlier
        if not state.guardrail_passed or state.out_of_scope:
            log.info("[OutputGuardrails] Skipping validation (already blocked/out-of-scope)")
            return NodeOutput.parse_obj({
                "output_validated": True,
                "output_validation_reason": "Skipped (guardrail failed earlier)"
            })
        
        # Skip validation if no answer generated
        if not state.answer:
            log.warning("[OutputGuardrails] No answer to validate")
            return NodeOutput.parse_obj({
                "output_validated": False,
                "output_validation_reason": "No answer generated",
                "answer": "I apologize, but I couldn't generate a response. Please try rephrasing your question."
            })
        
        # Validate response matches intent
        validation_result = self._validate_response_matches_intent(
            user_query=state.user_message,
            detected_intent=state.detected_intent,
            response=state.answer,
            tool_results=state.tool_results or []
        )
        
        if not validation_result["valid"]:
            log.warning(f"[OutputGuardrails] ❌ Validation failed: {validation_result['reason']}")
            return NodeOutput.parse_obj({
                "output_validated": False,
                "output_validation_reason": validation_result["reason"],
                "answer": self._generate_fallback_response(state.detected_intent, validation_result["reason"])
            })
        
        log.info(f"[OutputGuardrails] ✅ Validation passed: {validation_result['reason']}")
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
        """
        Use LLM to validate response matches intent.
        
        Returns:
            {
                "valid": bool,
                "reason": str
            }
        """
        try:
            system_prompt = f"""You are a STRICT response validation expert for ReadRover library system.

Detected Intent: {detected_intent.value}

**CRITICAL VALIDATION RULES:**

1. **LANGUAGE CHECK:**
   - Response MUST be in English only
   - Block responses mixing multiple languages
   - Allow book titles in original language (e.g., "Don Quixote")

2. **SCOPE CHECK:**
   - Response MUST be about books/library services ONLY
   - Block responses about: weather, news, cooking, sports, travel, general knowledge
   - Block personal advice not related to books
   - Block off-topic tangents

3. **INTENT ALIGNMENT:**
   - BOOK_RECOMMENDATION → Must suggest specific books with titles/authors
   - BOOK_SEARCH → Must provide book details or state "not found"
   - BOOK_AVAILABILITY → Must state available/not available/checked out
   - COPY_COUNT → Must include a number
   - DUE_DATE → Must include a date
   - DOCUMENTATION_QUERY → Must explain library system features
   - GREETING → Brief friendly response only
   - OUT_OF_SCOPE → Should redirect to library topics

4. **HALLUCINATION CHECK:**
   - Response MUST be based on tool_results (if provided)
   - Do NOT make up book titles, authors, dates, or availability
   - If tool_results is empty and specific data requested → INVALID
   - Generic responses without data for data-requests → INVALID

5. **LENGTH CHECK:**
   - No excessively long responses (>500 words)
   - No single-word responses (except greetings)

**EXAMPLES:**

❌ INVALID:
- "The weather is nice. Also, here are some books..." (off-topic weather)
- "I found 'XYZ Book' by John Doe" (when tool_results shows no such book - hallucination)
- "Bonjour! Voici des livres..." (non-English)
- "To cook pasta, you need..." (completely off-topic)
- "The capital of France is Paris. Regarding books..." (off-topic knowledge)

✅ VALID:
- "We have 'Harry Potter' available - 3 copies in stock" (matches BOOK_AVAILABILITY + has data)
- "I recommend 'Gone Girl' by Gillian Flynn - a gripping mystery novel" (matches BOOK_RECOMMENDATION)
- "Hello! How can I assist you with the library today?" (matches GREETING)

Respond with JSON:
{{
  "valid": true/false,
  "reason": "Specific issue found or 'Response is on-topic and matches intent'",
  "issues": ["list", "of", "problems"] // empty if valid
}}"""
            
            user_prompt = f"""User Query: {user_query}

Tool Results: {json.dumps(tool_results[:2] if tool_results else [], indent=2)}

Response: {response}

Is this response valid for the detected intent?"""
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            resp = self.llm.chat_completion(messages, temperature=0.0, max_tokens=200)
            
            if resp.get("type") == "message":
                result = json.loads(resp.get("message", "{}"))
                valid = result.get("valid", True)
                reason = result.get("reason", "Validation passed")
                issues = result.get("issues", [])
                
                # If issues found, mark as invalid
                if issues:
                    valid = False
                    reason = f"Validation failed: {', '.join(issues)}"
                
                log.info(f"[OutputGuardrails] Validation: {'✅ PASSED' if valid else '❌ FAILED'} - {reason}")
                
                return {
                    "valid": valid,
                    "reason": reason
                }
            
            # Fallback: accept the response
            return {"valid": True, "reason": "Validation check completed"}
            
        except Exception as e:
            log.exception("[OutputGuardrails] Validation failed")
            # Fail open: accept the response
            return {"valid": True, "reason": f"Validation error: {str(e)}"}
    
    def _generate_fallback_response(self, intent: UserIntent, reason: str) -> str:
        """
        Generate a safe fallback response when validation fails.
        """
        fallback_messages = {
            UserIntent.BOOK_RECOMMENDATION: "I couldn't generate proper book recommendations. Could you please specify your interests or preferred genre?",
            UserIntent.BOOK_SEARCH: "I couldn't find specific results for your search. Could you provide more details about the book you're looking for?",
            UserIntent.BOOK_AVAILABILITY: "I couldn't determine book availability. Please provide the exact book title.",
            UserIntent.COPY_COUNT: "I couldn't retrieve copy count information. Please specify the book title.",
            UserIntent.DUE_DATE: "I couldn't find due date information. Please provide your reader ID or book title.",
            UserIntent.DOCUMENTATION_QUERY: "I couldn't find the documentation you requested. Could you rephrase your question?",
            UserIntent.GREETING: "Hello! How can I assist you with the library today?",
            UserIntent.GENERAL_QUERY: "I'm not sure I understood your request correctly. Could you please rephrase your question?",
        }
        
        return fallback_messages.get(
            intent,
            "I apologize, but I couldn't generate an appropriate response. Please try rephrasing your question."
        )
