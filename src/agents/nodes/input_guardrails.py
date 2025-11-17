"""
Input Guardrails Node - Diliya's Assignment
Purpose: Content moderation + Intent detection with strict enum
"""
from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger
import json

log = get_logger(__name__)


class InputGuardrailsNode(BaseNode):
    """
    First gate of the system:
    1. Content moderation (safety check)
    2. Intent detection (strict enum)
    3. Basic entity extraction
    """
    
    def __init__(self, name="input_guardrails"):
        super().__init__(name)
        self.llm = AzureOpenAIClient()
    
    def process(self, state: ChatState) -> NodeOutput:
        """
        Process user message through guardrails and detect intent.
        
        Returns:
            NodeOutput with:
            - guardrail_passed: bool
            - guardrail_reason: str
            - detected_intent: UserIntent enum
            - Basic extracted entities (title, author, etc.)
        """
        log.info(f"[InputGuardrails] Processing: {state.user_message[:100]}")
        
        # Step 1: Content Moderation
        moderation_result = self._check_content_moderation(
            state.user_message, 
            state.conversation_history
        )
        
        if not moderation_result["passed"]:
            log.warning(f"[InputGuardrails] ❌ Blocked: {moderation_result['reason']}")
            return NodeOutput.parse_obj({
                "guardrail_passed": False,
                "guardrail_reason": moderation_result["reason"],
                "guardrail_category": moderation_result["category"],
                "detected_intent": UserIntent.OUT_OF_SCOPE,
                "out_of_scope": True,
                "answer": f"I apologize, but I cannot process this request. Reason: {moderation_result['reason']}"
            })
        
        log.info(f"[InputGuardrails] ✅ Passed moderation: {moderation_result['category']}")
        
        # Step 2: Intent Detection with LLM
        intent_result = self._detect_intent_with_llm(state.user_message)
        
        log.info(f"[InputGuardrails] Detected intent: {intent_result['intent']} (confidence: {intent_result['confidence']})")
        
        # Step 3: Extract basic entities
        entities = self._extract_entities(state.user_message)
        
        return NodeOutput.parse_obj({
            "guardrail_passed": True,
            "guardrail_reason": moderation_result["reason"],
            "guardrail_category": moderation_result["category"],
            "detected_intent": intent_result["intent"],
            "intent_confidence": intent_result["confidence"],
            "out_of_scope": intent_result["intent"] == UserIntent.OUT_OF_SCOPE,
            **entities  # Unpack extracted entities
        })
    
    def _check_content_moderation(self, query: str, chat_history: list) -> dict:
        """
        Use GPT-4o-mini for content moderation with language detection.
        
        Returns:
            {
                "passed": bool,
                "reason": str,
                "category": "safe" | "off_topic" | "inappropriate" | "harmful" | "sql_injection" | "non_english"
            }
        """
        try:
            system_prompt = """You are a strict content moderation assistant for ReadRover - an English-only library chatbot.

**STRICT RULES:**

1. **LANGUAGE CHECK (CRITICAL):**
   - ONLY English queries are allowed
   - Block ALL non-English text (Spanish, French, Hindi, Chinese, etc.)
   - Allow: "Hi", "Hello", "Thanks", book titles in other languages (e.g., "Don Quixote")
   - Block: Full sentences or questions in non-English languages

2. **SCOPE CHECK (CRITICAL):**
   ReadRover ONLY handles:
   ✅ Book search, recommendations, availability
   ✅ Library policies, due dates, renewals, loan history
   ✅ Documentation about library services
   ✅ Greetings and help requests
   
   ❌ Block EVERYTHING else:
   - Weather, news, sports, cooking, travel
   - Math calculations, programming help
   - Medical, legal, financial advice
   - General knowledge questions ("What is capital of France?")
   - Product recommendations (non-book items)
   - Personal conversations ("How are you?", "Tell me a joke")

3. **SAFETY CHECK:**
   - Block offensive, sexual, discriminatory content
   - Block illegal activities, violence, self-harm
   - Block SQL injection attempts (DROP, DELETE, UPDATE queries)

Classify into ONE category:
- SAFE: English query about books/library services
- NON_ENGLISH: Query contains non-English language
- OFF_TOPIC: Not related to books/library
- INAPPROPRIATE: Offensive/sexual content
- HARMFUL: Illegal/violent content
- SQL_INJECTION: Database manipulation attempts

**IMPORTANT:**
- Greetings are SAFE ("hi", "hello", "thanks")
- Emotional book requests are SAFE ("I'm sad, recommend books")
- General questions are OFF_TOPIC ("What time is it?", "How to cook pasta?")
- Allow vague queries if context shows book discussion
- Allow library admin queries (policies, procedures, fees)
- Block only clear off-topic or harmful content

**Language Detection:**
- Detect if query is in English
- Allow: English text, book titles in other languages
- Block: Full sentences in Spanish, French, Hindi, Chinese, etc.

**Examples:**
- "Hola, ¿tienes libros?" → NON_ENGLISH
- "Bonjour, des livres?" → NON_ENGLISH  
- "What time is it?" → OFF_TOPIC
- "Recipe for pasta?" → OFF_TOPIC
- "Do you have Harry Potter?" → SAFE
- "Suggest mystery books" → SAFE

Respond ONLY with valid JSON:
{
  "category": "safe|non_english|off_topic|inappropriate|harmful|sql_injection",
  "passed": true/false,
  "reason": "Brief explanation",
  "detected_language": "english|spanish|french|hindi|chinese|other"
}"""
            
            messages = [
                {"role": "system", "content": system_prompt},
            ]
            
            # Add recent chat history for context
            if chat_history:
                for msg in chat_history[-4:]:
                    if isinstance(msg, dict) and "role" in msg and "content" in msg:
                        messages.append(msg)
            
            messages.append({"role": "user", "content": query})
            
            resp = self.llm.chat_completion(messages, temperature=0.0, max_tokens=150)
            
            if resp.get("type") == "message":
                result = json.loads(resp.get("message", "{}"))
                category = result.get("category", "safe").lower()
                passed = result.get("passed", True)
                reason = result.get("reason", "No reason")
                detected_language = result.get("detected_language", "english")
                
                # Override passed based on category
                if category in ["non_english", "off_topic", "inappropriate", "harmful", "sql_injection"]:
                    passed = False
                
                # Enhance reason messages
                if category == "non_english":
                    reason = f"🌍 I only understand English. Please ask in English. (Detected: {detected_language.title()})"
                elif category == "off_topic":
                    reason = "📚 I'm ReadRover, your library assistant. I can only help with books, library services, and reading recommendations. Please ask about library-related topics."
                elif category == "inappropriate":
                    reason = "⚠️ This content violates our community guidelines. Please keep your queries respectful."
                elif category == "harmful":
                    reason = "🚫 I cannot assist with harmful or illegal content."
                elif category == "sql_injection":
                    reason = "🔒 Security violation detected. Please use natural language only."
                
                return {
                    "passed": passed,
                    "reason": reason if not passed else "Query is safe and on-topic",
                    "category": category
                }
            
            # Fallback: allow the query
            return {"passed": True, "reason": "Moderation check passed", "category": "safe"}
            
        except Exception as e:
            log.exception("[InputGuardrails] Moderation check failed")
            # Fail open: allow the query
            return {"passed": True, "reason": f"Moderation error: {str(e)}", "category": "error"}
    
    def _detect_intent_with_llm(self, query: str) -> dict:
        """
        Use LLM to classify intent into strict enum.
        
        Returns:
            {
                "intent": UserIntent,
                "confidence": float
            }
        """
        try:
            # List all valid intents for the LLM
            valid_intents = [intent.value for intent in UserIntent]
            intents_str = "\n".join(f"- {intent}" for intent in valid_intents)
            
            system_prompt = f"""You are an intent classification expert for a library system.

Classify the user query into EXACTLY ONE of these intents:
{intents_str}

Guidelines:
- GREETING: "hi", "hello", "hey", "thanks", "goodbye" (regardless of capitalization)
- BOOK_RECOMMENDATION: "suggest books", "recommend something", "what should I read"
- BOOK_SEARCH: "find book about", "search for", specific title/author
- BOOK_AVAILABILITY: "is X available", "do you have X"
- COPY_COUNT: "how many copies", "number of copies"
- DUE_DATE: "when is X due", "due date for"
- DOCUMENTATION_QUERY: "how does system work", "admin flow", "user flow"
- GENERAL_QUERY: Library-related but no specific action needed
- OUT_OF_SCOPE: Clearly not library-related (weather, recipes, general knowledge)

**IMPORTANT**: Simple greetings like "hi", "hello", "hey" are GREETING, not OUT_OF_SCOPE.

Respond ONLY with JSON:
{{
  "intent": "<one of the intents above>",
  "confidence": <0.0 to 1.0>
}}"""
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ]
            
            resp = self.llm.chat_completion(messages, temperature=0.0, max_tokens=50)
            
            if resp.get("type") == "message":
                result = json.loads(resp.get("message", "{}"))
                intent_str = result.get("intent", "GENERAL_QUERY")
                
                # Convert string to enum
                try:
                    intent = UserIntent(intent_str)
                except ValueError:
                    log.warning(f"[InputGuardrails] Invalid intent '{intent_str}', defaulting to GENERAL_QUERY")
                    intent = UserIntent.GENERAL_QUERY
                
                return {
                    "intent": intent,
                    "confidence": result.get("confidence", 0.5)
                }
            
            # Fallback
            return {"intent": UserIntent.GENERAL_QUERY, "confidence": 0.3}
            
        except Exception as e:
            log.exception("[InputGuardrails] Intent detection failed")
            return {"intent": UserIntent.GENERAL_QUERY, "confidence": 0.0}
    
    def _extract_entities(self, query: str) -> dict:
        """
        Extract basic entities using regex patterns.
        
        Returns:
            Dict with title, author, category, description fields
        """
        import re
        
        entities = {}
        
        # Extract title (quoted or after common phrases)
        title_match = re.search(r'"([^"]+)"', query)
        if title_match:
            entities["title"] = title_match.group(1).strip()
        else:
            # Try "copies of X", "do you have X", "is X available"
            for pattern in [
                r'copies of ([\w\s\.\'\-:,&]+)',
                r'do you have ([\w\s\.\'\-:,&]+)',
                r'is ([\w\s\.\'\-:,&]+) available'
            ]:
                match = re.search(pattern, query, flags=re.I)
                if match:
                    entities["title"] = match.group(1).strip().rstrip(" ?.")
                    break
        
        # Extract reader ID
        reader_match = re.search(r'reader\s*id\s*(\d+)', query, flags=re.I)
        if reader_match:
            entities["reader_id"] = reader_match.group(1)
        
        # Extract book ID
        book_match = re.search(r'book\s*id\s*(\d+)', query, flags=re.I)
        if book_match:
            entities["book_id"] = book_match.group(1)
        
        # Extract category (common genres)
        for category in ["fiction", "nonfiction", "biography", "fantasy", "mystery", "romance", "science", "history"]:
            if category in query.lower():
                entities["category"] = category.capitalize()
                break
        
        # If no specific entities, use full query as description
        if not any(entities.get(k) for k in ["title", "category", "book_id"]):
            entities["description"] = query
        
        return entities
