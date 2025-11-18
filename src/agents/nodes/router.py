from __future__ import annotations
import re
from typing import Optional, List, Dict

from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.core.logger import get_logger
from src.adapters.azure_openai import AzureOpenAIClient

log = get_logger(__name__)

INTENT_RECOMMEND     = "BOOK_RECOMMENDATION"
INTENT_AVAILABILITY  = "BOOK_AVAILABILITY"
INTENT_DUE_DATE      = "DUE_DATE"
INTENT_COPY_COUNT    = "COPY_COUNT"
INTENT_DOCUMENTATION = "DOCUMENTATION_QUERY"
INTENT_GENERAL       = "GENERAL_QUERY"
INTENT_GREETING      = "GREETING"
INTENT_OOS           = "OUT_OF_SCOPE"


DOC_PATTERNS = [
    r"user flow",
    r"admin flow",
    r"system flow",
    r"architecture",
    r"documentation",
    r"readrover",
    r"how .* works",
    r"reservation flow",
    r"explain .* flow",
]

def is_doc_query(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t, flags=re.I) for p in DOC_PATTERNS)


def extract_title_from_history(conversation_history: List[Dict[str, str]]) -> Optional[str]:
    """Extract the most recently mentioned book title from conversation history."""
    if not conversation_history:
        return None
        
    # Look through recent messages for book titles
    for msg in reversed(conversation_history[-6:]):  # Check last 6 messages
        content = msg.get('content', '').strip()
        if not content:
            continue
            
        # Try to extract title from each message
        title = extract_title(content)
        if title:
            return title
            
        # Look for book mentions in assistant responses
        if msg.get('role') == 'assistant' and 'book' in content.lower():
            # Extract quoted titles from responses like "Yes, the book '1984' is available"
            quoted_match = re.search(r"'([^']+)'", content)
            if quoted_match:
                return quoted_match.group(1)
                
            # Extract titles after "book" mentions
            book_match = re.search(r"book\s+'?([^']+?)'?\s+(?:is|are)", content, re.I)
            if book_match:
                return book_match.group(1).strip("'\"")
                
    return None


def extract_title(text: str, conversation_history: Optional[List[Dict[str, str]]] = None) -> Optional[str]:
    """Enhanced title extraction with better patterns and conversation context."""
    try:
        # Remove common noise words to improve extraction
        clean_text = text.strip()
        
        # Handle contextual queries first (like "how many copies" without book title)
        if conversation_history and not any(pattern in clean_text.lower() for pattern in [
            'of ', '"', "'"  # Skip if already has "of", quotes, or specific book indicators
        ]):
            contextual_patterns = [
                r'\b(?:how many|copies|copy count|available)\b',
                r'\b(?:is it|are they|them)\b',
                r'\b(?:check|verify)\s+(?:availability|copies)\b'
            ]
            
            if any(re.search(pattern, clean_text, re.I) for pattern in contextual_patterns):
                history_title = extract_title_from_history(conversation_history)
                if history_title:
                    log.info(f"[extract_title] Using context title: {history_title} for query: {text}")
                    return history_title
        
        # Pattern 1: Quoted titles
        m = re.search(r'"([^"]+)"', clean_text)
        if m:
            return m.group(1).strip()
        
        # Pattern 2: "copies of TITLE" - improved to handle edge cases
        m = re.search(r'(?:copies of|copy of)\s+([\w\s\.\'\-:,&\(\)0-9]+?)(?:\s+(?:are|is)\s+available|\?|$)', clean_text, flags=re.I)
        if m:
            title = m.group(1).strip().rstrip(" ?.")
            if title and not title.lower() in ['available', 'there', 'any']:
                return title
        
        # Pattern 3: "do you have TITLE" - improved
        m = re.search(r'do you have\s+(?:the\s+)?([\w\s\.\'\-:,&\(\)0-9]+?)(?:\?|$)', clean_text, flags=re.I)
        if m:
            title = m.group(1).strip().rstrip(" ?.")
            if title and not title.lower() in ['any', 'some', 'copies']:
                return title
        
        # Pattern 4: "is TITLE available" - improved
        m = re.search(r'is\s+(?:the\s+)?([\w\s\.\'\-:,&\(\)0-9]+?)\s+available', clean_text, flags=re.I)
        if m:
            title = m.group(1).strip()
            if title and len(title) > 1:
                return title
        
        # Pattern 5: "check availability for TITLE" - new pattern
        m = re.search(r'(?:check|verify)\s+availability\s+(?:for|of)\s+(?:the\s+)?([\w\s\.\'\-:,&\(\)0-9]+?)(?:\?|$)', clean_text, flags=re.I)
        if m:
            title = m.group(1).strip().rstrip(" ?.")
            if title and len(title) > 1:
                return title
        
        # Pattern 6: "TITLE availability" or "availability of TITLE"
        m = re.search(r'(?:availability\s+(?:of|for)\s+)?(?:the\s+)?([\w\s\.\'\-:,&\(\)0-9]+?)\s+availability', clean_text, flags=re.I)
        if m:
            title = m.group(1).strip()
            if title and len(title) > 1 and not title.lower() in ['check', 'verify']:
                return title
        
        # Pattern 7: Look for numbers (like "1984") as potential book titles
        m = re.search(r'\b(\d{4})\b', clean_text)
        if m:
            potential_year = m.group(1)
            # Check if it's likely a book title (common book years)
            if int(potential_year) >= 1800 and int(potential_year) <= 2100:
                return potential_year
        
        # Pattern 8: Capitalized words (fallback) - improved
        caps = re.findall(r'\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\b', clean_text)
        if caps:
            # Filter out common non-title words
            filtered_caps = [cap for cap in caps if cap.lower() not in 
                           ['Check', 'The', 'Book', 'Available', 'Copies', 'Murder', 'Club'] and len(cap) > 2]
            if filtered_caps:
                return filtered_caps[-1].strip()
        
        return None
        
    except Exception as e:
        log.warning(f"[extract_title] Error extracting title from '{text}': {e}")
        return None


def extract_book_id(text: str) -> Optional[str]:
    m = re.search(r'book\s*id\s*(\d+)', text, flags=re.I)
    return m.group(1) if m else None


def extract_user_id(text: str) -> Optional[str]:
    m = re.search(r'(?:reader|user)\s*id\s*(\d+)', text, flags=re.I)
    return m.group(1) if m else None


class IntentClassifier:
    def __init__(self):
        self.llm = AzureOpenAIClient(deployment="gpt-4o-mini")
        self.fallback_count = 0

    def classify(self, text: str) -> str:
        """Classify text with improved error handling and fallback logic."""
        prompt = (
            "Classify this user query into exactly ONE label:\n"
            "BOOK_RECOMMENDATION, BOOK_AVAILABILITY, DUE_DATE, COPY_COUNT, GENERAL_QUERY.\n"
            "Return ONLY the label."
        )

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": text}
        ]

        try:
            resp = self.llm.chat_completion(messages, temperature=0.0, max_tokens=3)
            if resp.get("type") == "message":
                label = resp.get("message", "").strip()
            else:
                label = ""
                
            # Reset fallback count on success
            self.fallback_count = 0
            
        except Exception as e:
            self.fallback_count += 1
            log.warning(f"[IntentClassifier] API error #{self.fallback_count}: {e}")
            
            # Use rule-based fallback when API fails
            return self._rule_based_classify(text)

        allowed = {
            INTENT_RECOMMEND, INTENT_AVAILABILITY,
            INTENT_DUE_DATE, INTENT_COPY_COUNT,
            INTENT_GENERAL
        }
        return label if label in allowed else INTENT_GENERAL
    
    def _rule_based_classify(self, text: str) -> str:
        """Fallback rule-based classification when LLM fails."""
        t_low = text.lower()
        
        # High-confidence patterns
        if any(pattern in t_low for pattern in ["available", "do you have", "availability"]):
            return INTENT_AVAILABILITY
        elif any(pattern in t_low for pattern in ["copies", "how many", "copy count"]):
            return INTENT_COPY_COUNT
        elif any(pattern in t_low for pattern in ["due date", "when due", "return"]) and "book" in t_low:
            return INTENT_DUE_DATE
        elif any(pattern in t_low for pattern in ["recommend", "suggest", "find me"]):
            return INTENT_RECOMMEND
        
        # Default to availability for book-related queries
        if any(word in t_low for word in ["book", "title", "author", "library"]):
            return INTENT_AVAILABILITY
            
        return INTENT_GENERAL


class RouterNode(BaseNode):
    def __init__(self, name="router"):
        super().__init__(name)
        self.classifier = IntentClassifier()

    def process(self, state: ChatState) -> NodeOutput:
        text = (state.user_message or "").strip()
        t_low = text.lower()

        log.info(f"[RouterNode] Processing: {text}")

        if hasattr(state, 'detected_intent') and state.detected_intent:
            existing_intent = state.detected_intent.value if hasattr(state.detected_intent, 'value') else state.detected_intent
            log.info(f"[RouterNode] Input Guardrails provided intent: {existing_intent}")
            
            title = extract_title(text, state.conversation_history)
            book_id = extract_book_id(text)
            user_id = extract_user_id(text)
            
            if existing_intent == "OUT_OF_SCOPE":
                log.info("[RouterNode] Honoring OUT_OF_SCOPE from Input Guardrails")
                return NodeOutput.parse_obj({
                    "detected_intent": INTENT_OOS,
                    "out_of_scope": True,
                })
            elif existing_intent == "GREETING":
                log.info("[RouterNode] Honoring GREETING from Input Guardrails")
                return NodeOutput.parse_obj({
                    "detected_intent": INTENT_GREETING,
                    "out_of_scope": False
                })
            else:
                log.info(f"[RouterNode] Honoring {existing_intent} from Input Guardrails")
                return NodeOutput.parse_obj({
                    "detected_intent": existing_intent,
                    "title": title,
                    "book_id": book_id,
                    "user_id": user_id,
                    "description": None if title else text,
                    "out_of_scope": False,
                })

        if is_doc_query(text):
            return NodeOutput.parse_obj({
                "detected_intent": INTENT_DOCUMENTATION,
                "description": text,
                "out_of_scope": False,
            })

        title = extract_title(text, state.conversation_history)
        book_id = extract_book_id(text)
        user_id = extract_user_id(text)

        # Enhanced rule-based intent detection
        rule_intent = None
        if any(k in t_low for k in ["copies of", "how many copies", "copy count", "copies are", "many copies"]):
            rule_intent = INTENT_COPY_COUNT
        elif any(k in t_low for k in ["due date", "return", "when due", "overdue"]):
            rule_intent = INTENT_DUE_DATE
        elif any(k in t_low for k in ["available", "do you have", "availability", "check availability", "is available"]):
            rule_intent = INTENT_AVAILABILITY
        elif any(k in t_low for k in ["recommend", "suggest", "find me", "looking for"]):
            rule_intent = INTENT_RECOMMEND
        
        # Log rule-based detection
        if rule_intent:
            log.info(f"[RouterNode] Rule-based detection: {rule_intent}")

        final_intent = rule_intent or self.classifier.classify(text)

        if final_intent == INTENT_OOS:
            return NodeOutput.parse_obj({
                "detected_intent": INTENT_OOS,
                "out_of_scope": True,
            })

        if final_intent == INTENT_GENERAL:
            library_keywords = ["book", "library", "read", "borrow", "loan", "reserve", "author", "title"]
            has_library_context = any(kw in t_low for kw in library_keywords)

            if not has_library_context and title is None and book_id is None and user_id is None:
                return NodeOutput.parse_obj({
                    "detected_intent": INTENT_OOS,
                    "out_of_scope": True,
                })
            elif has_library_context:
                final_intent = INTENT_RECOMMEND

        return NodeOutput.parse_obj({
            "detected_intent": final_intent,
            "title": title,
            "book_id": book_id,
            "user_id": user_id,
            "description": text,
            "out_of_scope": False,
        })