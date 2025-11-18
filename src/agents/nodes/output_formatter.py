from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger
from pydantic import BaseModel, Field, ValidationError
from typing import List, Dict, Any, Optional
import json

log = get_logger(__name__)


class BookInfo(BaseModel):
    title: str
    author: Optional[str] = None
    category: Optional[str] = None
    description: Optional[str] = None
    book_id: Optional[str] = None
    image_url: Optional[str] = None
    availability_status: Optional[str] = None


class LoanInfo(BaseModel):
    loan_id: Optional[str] = None
    book_title: str
    due_date: str
    user_id: Optional[str] = None
    status: str = "active"


class FormattedResponse(BaseModel):
    intent: str
    answer: str
    data: Optional[Dict[str, Any]] = Field(default_factory=dict)
    books: List[BookInfo] = Field(default_factory=list)
    loans: List[LoanInfo] = Field(default_factory=list)
    images: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class OutputFormatterNode(BaseNode):

    MAX_RETRIES = 3

    def __init__(self, name="output_formatter"):
        super().__init__(name)
        self.llm = AzureOpenAIClient()

    def process(self, state: ChatState) -> NodeOutput:
        log.info(f"[OutputFormatter] Formatting response for intent: {state.detected_intent}")

        if state.needs_clarification:
            return self._format_clarification_response(state)

        if state.out_of_scope or not state.guardrail_passed:
            return self._format_rejection_response(state)

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                log.info(f"[OutputFormatter] Attempt {attempt}/{self.MAX_RETRIES}")

                response_data = self._generate_structured_response(state)

                formatted = FormattedResponse(**response_data)

                log.info(f"[OutputFormatter]  Valid response generated on attempt {attempt}")
                log.info(f"[OutputFormatter] Formatted response:\n{json.dumps(formatted.dict(), indent=2)}")

                return NodeOutput.parse_obj({
                    "formatted_response": formatted.dict(),
                    "response_format_valid": True,
                    "format_retry_count": attempt - 1,
                    "answer": formatted.answer
                })

            except ValidationError as e:
                log.warning(f"[OutputFormatter]  Validation failed on attempt {attempt}: {str(e)}")

                if attempt < self.MAX_RETRIES:
                    continue
                else:
                    return self._format_fallback_response(state, str(e))

            except Exception as e:
                log.exception(f"[OutputFormatter] Error on attempt {attempt}")
                if attempt >= self.MAX_RETRIES:
                    return self._format_fallback_response(state, str(e))

        return self._format_fallback_response(state, "Max retries exceeded")

    def _generate_structured_response(self, state: ChatState) -> Dict[str, Any]:
        context = self._build_context(state)

        system_prompt = f"""You are a response formatter for a library system.

Intent: {state.detected_intent.value if state.detected_intent else 'UNKNOWN'}

Your task: Generate a structured JSON response based on the query and available data.

Response MUST be valid JSON matching this schema:
{{
  "intent": "{state.detected_intent.value if state.detected_intent else 'UNKNOWN'}",
  "answer": "human-friendly text response",
  "data": {{}},  // Optional: raw data
  "books": [  // List of BookInfo
    {{
      "title": "string",
      "author": "string or null",
      "category": "string or null",
      "description": "string or null",
      "book_id": "string or null",
      "image_url": "string or null",
      "availability_status": "available|not_available|unknown"
    }}
  ],
  "loans": [  // List of LoanInfo
    {{
      "loan_id": "string or null",
      "book_title": "string",
      "due_date": "string",
      "user_id": "string or null",
      "status": "active|overdue|returned"
    }}
  ],
  "images": ["url1", "url2"],  // List of image URLs
  "metadata": {{}}  // Additional context
}}

Guidelines:
- "answer" should be conversational and helpful
- Include book/loan info if available in context
- Use null for missing optional fields
- Ensure all JSON is properly escaped
- Be concise but complete
- DO NOT use emojis in the answer

Respond with ONLY the JSON object (no markdown, no explanation)."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Query: {state.user_message}\n\nContext:\n{context}"}
        ]

        resp = self.llm.chat_completion(messages, temperature=0.2, max_tokens=800)

        if resp.get("type") == "message":
            response_text = resp.get("message", "{}")

            response_text = response_text.strip()
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()

            return json.loads(response_text)

        return self._create_basic_response(state)

    def _build_context(self, state: ChatState) -> str:
        context_parts = []

        if state.sql_results:
            context_parts.append(f"SQL Results: {json.dumps(state.sql_results, indent=2)}")

        if state.vector_search_results:
            top_results = state.vector_search_results[:3]
            formatted_results = []
            for r in top_results:
                formatted_results.append({
                    "document": r.get("document", "")[:200],
                    "metadata": r.get("metadata", {}),
                    "confidence": r.get("confidence", 0.0),
                    "image_url": r.get("image_url")
                })
            context_parts.append(f"Vector Search Results: {json.dumps(formatted_results, indent=2)}")

        if state.image_urls:
            context_parts.append(f"Image URLs: {state.image_urls}")

        if state.search_confidence:
            context_parts.append(f"Search Confidence: {state.search_confidence:.2f}")

        return "\n\n".join(context_parts) if context_parts else "No additional context available"

    def _create_basic_response(self, state: ChatState) -> Dict[str, Any]:
        return {
            "intent": state.detected_intent.value if state.detected_intent else "UNKNOWN",
            "answer": "I found some information related to your query.",
            "data": {
                "sql_results": state.sql_results or {},
                "vector_results_count": len(state.vector_search_results) if state.vector_search_results else 0
            },
            "books": [],
            "loans": [],
            "images": state.image_urls or [],
            "metadata": {
                "confidence": state.search_confidence or 0.0,
                "tools_used": state.selected_tools or []
            }
        }

    def _format_clarification_response(self, state: ChatState) -> NodeOutput:
        formatted = FormattedResponse(
            intent="CLARIFICATION_NEEDED",
            answer="I need some more information. " + " ".join(state.clarify_prompts),
            metadata={
                "clarification_prompts": state.clarify_prompts,
                "detected_intent": state.detected_intent.value if state.detected_intent else None
            }
        )

        return NodeOutput.parse_obj({
            "formatted_response": formatted.dict(),
            "response_format_valid": True,
            "format_retry_count": 0,
            "answer": formatted.answer
        })

    def _format_rejection_response(self, state: ChatState) -> NodeOutput:
        answer = state.answer or "I'm unable to help with that request."

        formatted = FormattedResponse(
            intent="REJECTED",
            answer=answer,
            metadata={
                "reason": state.guardrail_reason or "Unknown",
                "category": state.guardrail_category or "Unknown"
            }
        )

        return NodeOutput.parse_obj({
            "formatted_response": formatted.dict(),
            "response_format_valid": True,
            "format_retry_count": 0,
            "answer": formatted.answer
        })

    def _format_fallback_response(self, state: ChatState, error: str) -> NodeOutput:
        log.error(f"[OutputFormatter] All retries failed: {error}")

        formatted = FormattedResponse(
            intent=state.detected_intent.value if state.detected_intent else "UNKNOWN",
            answer="I apologize, but I'm having trouble formatting the response. Please try again.",
            metadata={
                "error": error,
                "retry_count": self.MAX_RETRIES
            }
        )

        return NodeOutput.parse_obj({
            "formatted_response": formatted.dict(),
            "response_format_valid": False,
            "format_retry_count": self.MAX_RETRIES,
            "answer": formatted.answer
        })