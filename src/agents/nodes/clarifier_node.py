"""
Clarifier Node - Jino's Assignment
Purpose: Intent clarification and question rephrasing
"""
from typing import List, Dict, Any
from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent, get_required_fields
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger
import json

log = get_logger(__name__)


class ClarifierNode(BaseNode):
    """
    Intent clarifier and query enhancer:
    1. Validate required fields for intent
    2. Rephrase vague queries for better search
    3. Generate clarification prompts if needed
    4. Enhance query with context from conversation
    """
    
    def __init__(self, name="clarifier"):
        super().__init__(name)
        self.llm = AzureOpenAIClient()
    
    def process(self, state: ChatState) -> NodeOutput:
        """
        Clarify intent and rephrase query if needed.
        
        Returns:
            NodeOutput with:
            - needs_clarification: bool
            - clarify_prompts: List[str]
            - rephrased_query: str (enhanced query for better search)
        """
        log.info(f"[Clarifier] Processing for intent: {state.detected_intent}")
        
        # Skip clarification for out-of-scope or simple intents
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
        
        # Step 1: Check for missing required fields
        missing_fields = self._check_missing_fields(state)
        
        if missing_fields:
            # Try to rephrase query to fill missing fields
            rephrase_result = self._rephrase_for_missing_fields(
                state.user_message,
                state.detected_intent,
                missing_fields,
                state.conversation_history
            )
            
            if rephrase_result["can_proceed"]:
                # Rephrasing helped, no clarification needed
                log.info(f"[Clarifier] Rephrased query: {rephrase_result['rephrased_query']}")
                return NodeOutput.parse_obj({
                    "needs_clarification": False,
                    "clarify_prompts": [],
                    "rephrased_query": rephrase_result["rephrased_query"]
                })
            else:
                # Need user clarification
                prompts = self._generate_clarification_prompts(
                    state.detected_intent,
                    missing_fields
                )
                log.info(f"[Clarifier] Needs clarification: {prompts}")
                return NodeOutput.parse_obj({
                    "needs_clarification": True,
                    "clarify_prompts": prompts,
                    "rephrased_query": None
                })
        
        # Step 2: Enhance query for better search (even if no missing fields)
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
        """
        Check if required fields for the intent are present.
        
        Returns:
            List of missing required field names
        """
        required_fields = get_required_fields(state.detected_intent)
        
        if not required_fields:
            return []
        
        missing = []
        
        for field in required_fields:
            # Check if field is present and non-empty
            value = getattr(state, field, None)
            if not value:
                missing.append(field)
        
        # Special handling for "at least one" requirements
        if state.detected_intent in [UserIntent.BOOK_RECOMMENDATION, UserIntent.BOOK_SEARCH]:
            # Need at least one of: category, description, title, author
            has_any = any([
                state.category,
                state.description,
                state.title,
                state.author
            ])
            if not has_any:
                return ["category_or_description"]
        
        if state.detected_intent == UserIntent.DUE_DATE:
            # Need at least one of: reader_id, title
            has_any = state.reader_id or state.title
            if not has_any:
                return ["reader_id_or_title"]
        
        return missing
    
    def _rephrase_for_missing_fields(
        self,
        query: str,
        intent: UserIntent,
        missing_fields: List[str],
        chat_history: list
    ) -> dict:
        """
        Use LLM to rephrase query by extracting info from context.
        
        Returns:
            {
                "can_proceed": bool,
                "rephrased_query": str
            }
        """
        try:
            system_prompt = f"""You are a query enhancement expert for a library system.

Intent: {intent.value}
Missing Fields: {', '.join(missing_fields)}

Your task: Check if the conversation history contains information to fill the missing fields.
If yes, rephrase the query to include that information.
If no, indicate that clarification is needed.

Respond ONLY with JSON:
{{
  "can_proceed": true/false,
  "rephrased_query": "enhanced query with context" or null,
  "reason": "explanation"
}}"""
            
            messages = [{"role": "system", "content": system_prompt}]
            
            # Add chat history for context
            if chat_history:
                for msg in chat_history[-6:]:
                    if isinstance(msg, dict) and "role" in msg and "content" in msg:
                        messages.append(msg)
            
            messages.append({"role": "user", "content": f"Current query: {query}"})
            
            resp = self.llm.chat_completion(messages, temperature=0.3, max_tokens=150)
            
            if resp.get("type") == "message":
                result = json.loads(resp.get("message", "{}"))
                return {
                    "can_proceed": result.get("can_proceed", False),
                    "rephrased_query": result.get("rephrased_query", query)
                }
            
            # Fallback
            return {"can_proceed": False, "rephrased_query": query}
            
        except Exception as e:
            log.exception("[Clarifier] Rephrasing failed")
            return {"can_proceed": False, "rephrased_query": query}
    
    def _generate_clarification_prompts(
        self,
        intent: UserIntent,
        missing_fields: List[str]
    ) -> List[str]:
        """
        Generate user-friendly clarification prompts.
        """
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
        """
        Enhance query for better vector search (even without missing fields).
        
        This rephrases vague queries into more specific search queries.
        """
        try:
            # Build context from extracted entities
            context_parts = []
            if state.title:
                context_parts.append(f"Book title: {state.title}")
            if state.author:
                context_parts.append(f"Author: {state.author}")
            if state.category:
                context_parts.append(f"Category: {state.category}")
            
            context_str = ", ".join(context_parts) if context_parts else "None"
            
            system_prompt = f"""You are a query enhancement expert for semantic search.

Intent: {intent.value}
Extracted Info: {context_str}

Your task: Rephrase the query to be more specific and searchable.
- Add extracted information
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
            
            resp = self.llm.chat_completion(messages, temperature=0.2, max_tokens=100)
            
            if resp.get("type") == "message":
                result = json.loads(resp.get("message", "{}"))
                enhanced = result.get("enhanced_query", query)
                return enhanced if enhanced else query
            
            return query
            
        except Exception as e:
            log.exception("[Clarifier] Query enhancement failed")
            return query
