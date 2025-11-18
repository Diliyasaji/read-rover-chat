from typing import List, Dict, Any
from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent, get_required_fields
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger
import json

log = get_logger(__name__)


class ClarifierNode(BaseNode):

    def __init__(self, name="clarifier"):
        super().__init__(name)
        self.llm = AzureOpenAIClient()

    def process(self, state: ChatState) -> NodeOutput:
        log.info(f"[Clarifier] Processing for intent: {state.detected_intent}")

        if state.out_of_scope or state.detected_intent in [
            UserIntent.GREETING,
            UserIntent.OUT_OF_SCOPE,
            UserIntent.SYSTEM_HELP
        ]:
            log.info("[Clarifier] Skipping clarification (simple intent)")
            return NodeOutput.parse_obj({
                "needs_clarification": False,
                "clarify_prompts": [],
                "rephrased_query": None
            })

        missing_fields = self._check_missing_fields(state)
        state.missing_fields = missing_fields

        if missing_fields:
            rephrase_result = self._rephrase_for_missing_fields(
                state.user_message,
                state.detected_intent,
                missing_fields,
                state.conversation_history
            )

            if rephrase_result["can_proceed"]:
                rephrased_query = rephrase_result["rephrased_query"]
                log.info(f"[Clarifier] Rephrased query: {rephrased_query}")
                
                # Extract information from the rephrased query to update state
                from src.agents.nodes.router import extract_title
                extracted_title = extract_title(rephrased_query)
                
                return NodeOutput.parse_obj({
                    "needs_clarification": False,
                    "clarify_prompts": [],
                    "rephrased_query": rephrased_query,
                    "title": extracted_title if extracted_title else state.title
                })
            else:
                prompts = self._generate_clarification_prompts(
                    state.detected_intent,
                    missing_fields
                )
                log.info(f"[Clarifier] Needs clarification: {prompts}")
                clarification_answer = " ".join(prompts)
                return NodeOutput.parse_obj({
                    "needs_clarification": True,
                    "clarify_prompts": prompts,
                    "answer": clarification_answer,
                    "rephrased_query": None
                })

        enhanced_query = self._enhance_query(
            state.user_message,
            state.detected_intent,
            state
        )

        log.info(f"[Clarifier] Enhanced query: {enhanced_query}")

        return NodeOutput.parse_obj({
            "needs_clarification": False,
            "clarify_prompts": [],
            "rephrased_query": enhanced_query if enhanced_query != state.user_message else None
        })

    def _check_missing_fields(self, state: ChatState) -> List[str]:
        required_fields = get_required_fields(state.detected_intent)

        if not required_fields:
            return []

        missing = []

        for field in required_fields:
            value = getattr(state, field, None)
            if not value:
                missing.append(field)

        if state.detected_intent in [UserIntent.BOOK_RECOMMENDATION, UserIntent.BOOK_SEARCH]:
            has_any = any([
                state.category,
                state.description,
                state.title,
                state.author
            ])
            if not has_any:
                return ["category_or_description"]

        if state.detected_intent == UserIntent.DUE_DATE:
            has_any = state.user_id or state.title
            if not has_any:
                return ["user_id_or_title"]

        return missing

    def _rephrase_for_missing_fields(
        self,
        query: str,
        intent: UserIntent,
        missing_fields: List[str],
        chat_history: list
    ) -> dict:
        try:
            system_prompt = f"""You are a query enhancement expert for a library system.

Intent: {intent.value}
Missing Fields: {', '.join(missing_fields)}

Your task: Check if the conversation history contains information to fill the missing fields.

Special handling for contextual queries:
- If query is "how many copies" and history mentions a book, add that book title
- If query lacks title but history discusses a specific book, include that book
- Look for book titles, authors, or subjects mentioned in recent conversation

If context is found, enhance the query with that information.
If no relevant context exists, indicate clarification is needed.

Respond ONLY with JSON:
{{
  "can_proceed": true/false,
  "rephrased_query": "enhanced query with context" or null,
  "reason": "explanation"
}}"""

            messages = [{"role": "system", "content": system_prompt}]

            if chat_history:
                # Include more conversation history for better context
                for msg in chat_history[-10:]:
                    if isinstance(msg, dict) and "role" in msg and "content" in msg:
                        messages.append(msg)

            messages.append({"role": "user", "content": f"Current query: {query}"})

            resp = self.llm.chat_completion(messages, temperature=0.3, max_tokens=200)

            if resp.get("type") == "message":
                result = json.loads(resp.get("message", "{}"))
                return {
                    "can_proceed": result.get("can_proceed", False),
                    "rephrased_query": result.get("rephrased_query", query)
                }

            return {"can_proceed": False, "rephrased_query": query}

        except Exception as e:
            log.exception("[Clarifier] Rephrasing failed")
            return {"can_proceed": False, "rephrased_query": query}

    def _generate_clarification_prompts(
        self,
        intent: UserIntent,
        missing_fields: List[str]
    ) -> List[str]:
        prompts = []

        field_prompts = {
            "title": "Could you please provide the book title?",
            "author": "Who is the author of the book?",
            "category": "What genre or category are you interested in? (e.g., Fiction, Mystery, Science)",
            "description": "Could you describe what kind of books you're looking for?",
            "reader_id": "Please provide your reader ID.",
            "category_or_description": "Could you specify a genre (e.g., Mystery, Romance) or describe what you're looking for?",
            "reader_id_or_title": "Please provide either your reader ID or the book title."
        }

        for field in missing_fields:
            prompt = field_prompts.get(field, f"Please provide the {field.replace('_', ' ')}.")
            prompts.append(prompt)

        return prompts

    def _enhance_query(
        self,
        query: str,
        intent: UserIntent,
        state: ChatState
    ) -> str:
        try:
            context_parts = []
            if state.title:
                context_parts.append(f"Book title: {state.title}")
            if state.author:
                context_parts.append(f"Author: {state.author}")
            if state.category:
                context_parts.append(f"Category: {state.category}")

            context_str = ", ".join(context_parts) if context_parts else "None"

            # Check for contextual queries that need conversation history
            conversation_context = ""
            if state.conversation_history:
                # Extract book mentions from recent conversation
                recent_history = state.conversation_history[-4:]  # Last 4 messages
                conversation_context = "\n".join([
                    f"{msg.get('role', 'user')}: {msg.get('content', '')}"
                    for msg in recent_history
                ])

            system_prompt = f"""You are a query enhancement expert for semantic search.

Intent: {intent.value}
Extracted Info: {context_str}

Recent Conversation:
{conversation_context}

Your task: Rephrase the query to be more specific and searchable.
- Add extracted information from current query
- Use conversation context for incomplete queries (e.g., "how many copies" -> "how many copies of 1984")
- Expand abbreviations
- Make implicit information explicit
- Keep it concise (max 2 sentences)

If query is already clear, return it unchanged.

Respond ONLY with JSON:
{{
  "enhanced_query": "rephrased query"
}}"""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Query: {query}"}
            ]

            resp = self.llm.chat_completion(messages, temperature=0.2, max_tokens=150)

            if resp.get("type") == "message":
                result = json.loads(resp.get("message", "{}"))
                enhanced = result.get("enhanced_query", query)
                return enhanced if enhanced else query

            return query

        except Exception as e:
            log.exception("[Clarifier] Query enhancement failed")
            return query