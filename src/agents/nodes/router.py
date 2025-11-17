# src/agents/nodes/router.py
from __future__ import annotations
import re
from typing import Optional

from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.core.logger import get_logger
from src.adapters.azure_openai import AzureOpenAIClient

log = get_logger(__name__)

# Intent labels
INTENT_RECOMMEND     = "BOOK_RECOMMENDATION"
INTENT_AVAILABILITY  = "BOOK_AVAILABILITY"
INTENT_DUE_DATE      = "DUE_DATE"
INTENT_COPY_COUNT    = "COPY_COUNT"
INTENT_DOCUMENTATION = "DOCUMENTATION_QUERY"
INTENT_GENERAL       = "GENERAL_QUERY"
INTENT_GREETING      = "GREETING"
INTENT_OOS           = "OUT_OF_SCOPE"


# ------------------------------------------------------------
# Documentation (RAG) identification
# ------------------------------------------------------------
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


# ------------------------------------------------------------
# Slot extraction helpers
# ------------------------------------------------------------
def extract_title(text: str) -> Optional[str]:
    # "Quoted Title"
    m = re.search(r'"([^"]+)"', text)
    if m:
        return m.group(1).strip()

    # “copies of X”
    m = re.search(r'copies of ([\w\s\.\'\-:,&]+)', text, flags=re.I)
    if m:
        return m.group(1).strip().rstrip(" ?.")

    # “do you have X”
    m = re.search(r'do you have ([\w\s\.\'\-:,&]+)', text, flags=re.I)
    if m:
        return m.group(1).strip().rstrip(" ?.")

    # “is X available”
    m = re.search(r'is ([\w\s\.\'\-:,&]+) available', text, flags=re.I)
    if m:
        return m.group(1).strip()

    # Capitalized sequence fallback
    caps = re.findall(r'\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\b', text)
    if caps:
        return caps[-1].strip()

    return None


def extract_book_id(text: str) -> Optional[str]:
    m = re.search(r'book\s*id\s*(\d+)', text, flags=re.I)
    return m.group(1) if m else None


def extract_reader_id(text: str) -> Optional[str]:
    m = re.search(r'reader\s*id\s*(\d+)', text, flags=re.I)
    return m.group(1) if m else None


# ------------------------------------------------------------
# LLM fallback classifier
# ------------------------------------------------------------
class IntentClassifier:
    def __init__(self):
        # Use faster GPT-4o-mini for intent classification
        self.llm = AzureOpenAIClient(deployment="gpt-4o-mini")

    def classify(self, text: str) -> str:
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
            resp = self.llm.chat_completion(messages, temperature=0.0, max_tokens=5)
            if resp.get("type") == "message":
                label = resp.get("message", "").strip()
            else:
                label = ""
        except Exception:
            return INTENT_GENERAL

        allowed = {
            INTENT_RECOMMEND, INTENT_AVAILABILITY,
            INTENT_DUE_DATE, INTENT_COPY_COUNT,
            INTENT_GENERAL
        }
        return label if label in allowed else INTENT_GENERAL


# ------------------------------------------------------------
# MAIN ROUTER NODE
# ------------------------------------------------------------
class RouterNode(BaseNode):
    def __init__(self, name="router"):
        super().__init__(name)
        self.classifier = IntentClassifier()

    def process(self, state: ChatState) -> NodeOutput:
        text = (state.user_message or "").strip()
        t_low = text.lower()

        log.info(f"[RouterNode] Processing: {text}")

        # 0) **RESPECT INPUT GUARDRAILS INTENT**
        # If Input Guardrails already detected GREETING or OUT_OF_SCOPE, don't override
        if hasattr(state, 'detected_intent') and state.detected_intent:
            existing_intent = state.detected_intent.value if hasattr(state.detected_intent, 'value') else state.detected_intent
            if existing_intent in ["GREETING", "OUT_OF_SCOPE"]:
                log.info(f"[RouterNode] Using Input Guardrails intent: {existing_intent}")
                if existing_intent == "OUT_OF_SCOPE":
                    return NodeOutput.parse_obj({
                        "detected_intent": INTENT_OOS,
                        "out_of_scope": True,
                    })
                else:  # GREETING
                    return NodeOutput.parse_obj({
                        "detected_intent": INTENT_GREETING,
                        "out_of_scope": False,
                        "answer": "Hello! How can I help you with our library today?"
                    })

        # 1) ⛳ DOCUMENTATION / RAG
        if is_doc_query(text):
            return NodeOutput.parse_obj({
                "detected_intent": INTENT_DOCUMENTATION,
                "description": text,
                "out_of_scope": False,
            })

        # 2) Extract slots
        title = extract_title(text)
        book_id = extract_book_id(text)
        reader_id = extract_reader_id(text)

        # 3) RULE-BASED intent (exact and reliable)
        rule_intent = None
        if any(k in t_low for k in ["copies of", "how many copies", "copy count"]):
            rule_intent = INTENT_COPY_COUNT
        elif any(k in t_low for k in ["due date", "return"]):
            rule_intent = INTENT_DUE_DATE
        elif any(k in t_low for k in ["available", "do you have"]):
            rule_intent = INTENT_AVAILABILITY
        elif any(k in t_low for k in ["recommend", "suggest"]):
            rule_intent = INTENT_RECOMMEND

        # 4) If rule didn't detect → LLM fallback
        final_intent = rule_intent or self.classifier.classify(text)

        # 5) **UNIVERSAL OUT-OF-SCOPE CHECK**
        # Check if already marked OUT_OF_SCOPE by Input Guardrails
        if final_intent == INTENT_OOS:
            return NodeOutput.parse_obj({
                "detected_intent": INTENT_OOS,
                "out_of_scope": True,
            })
        
        # Or if it's GENERAL_QUERY with no entities
        is_oos = (
            final_intent == INTENT_GENERAL
            and title is None
            and book_id is None
            and reader_id is None
            and not is_doc_query(text)
        )

        if is_oos:
            return NodeOutput.parse_obj({
                "detected_intent": INTENT_OOS,
                "out_of_scope": True,
            })

        # 6) Valid library query
        return NodeOutput.parse_obj({
            "detected_intent": final_intent,
            "title": title,
            "book_id": book_id,
            "reader_id": reader_id,
            "description": None if title else text,
            "out_of_scope": False,
        })
