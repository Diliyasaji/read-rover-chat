# src/agents/nodes/router.py
from typing import Dict, Any
from agents.state import ChatState
from agents.engine import BaseNode, NodeOutput
from core.logger import get_logger
import re

log = get_logger(__name__)

# Intent constants
INTENT_RECOMMEND = "BOOK_RECOMMENDATION"
INTENT_AVAILABILITY = "BOOK_AVAILABILITY"
INTENT_DUE_DATE = "DUE_DATE"
INTENT_COPY_COUNT = "COPY_COUNT"
INTENT_GENERAL = "GENERAL_QUERY"


class RouterNode(BaseNode):
    def __init__(self, name: str = "router"):
        super().__init__(name)

    # -------------------------------------------------------
    # INTENT DETECTION
    # -------------------------------------------------------
    def _rule_intent(self, text: str) -> str:
        t = text.lower().strip()

        # Due date queries
        if any(k in t for k in ["due date", "when is", "return date", "due on"]):
            return INTENT_DUE_DATE

        # Copies count queries
        if any(k in t for k in ["how many copies", "copies of", "how many"]):
            return INTENT_COPY_COUNT

        # Availability check
        if any(k in t for k in ["do you have", "is there", "available", "availability", "check if"]):
            return INTENT_AVAILABILITY

        # Recommendation queries
        if any(k in t for k in ["recommend", "looking for", "books about", "suggest", "related to"]):
            return INTENT_RECOMMEND

        # Very short queries → treat as availability
        if len(t.split()) <= 4 and re.search(r"[a-z0-9]", t):
            return INTENT_AVAILABILITY

        return INTENT_GENERAL

    # -------------------------------------------------------
    # SLOT EXTRACTION
    # -------------------------------------------------------
    def _extract_slots(self, text: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        t = text.lower()

        # -------------------------
        # 1. Title in quotes
        # -------------------------
        m = re.search(r'["“](.+?)["”]', text)
        if m:
            out["title"] = m.group(1).strip()
            return out  # quotes take highest priority

        # -------------------------
        # 2. Known book/franchise keywords
        # -------------------------
        book_keywords = [
            "harry potter", "harry poter", "harry porter",
            "hogwarts", "philosopher's stone", "chamber of secrets",
            "goblet of fire", "order of the phoenix",
            "lord of the rings", "lotr", "hobbit",
            "percy jackson", "twilight"
        ]

        for kw in book_keywords:
            if kw in t:
                out["title"] = kw.title()
                break

        # -------------------------
        # 3. Author extraction
        # -------------------------
        m = re.search(r'\bby\s+([A-Z][a-zA-Z .-]{2,80})', text)
        if m:
            out["author"] = m.group(1).strip()

        # -------------------------
        # 4. Category extraction
        # -------------------------
        category_keywords = [
            "fantasy", "fiction", "magic", "novel",
            "adventure", "mystery", "science", "romance",
            "thriller"
        ]

        for kw in category_keywords:
            if kw in t:
                out["category"] = kw
                break

        # -------------------------
        # 5. Fallback: treat as description
        # -------------------------
        if not out:
            out["description"] = text

        return out

    # -------------------------------------------------------
    # MAIN PROCESS
    # -------------------------------------------------------
    def process(self, state: ChatState) -> NodeOutput:
        msg = state.user_message or ""

        intent = self._rule_intent(msg)
        slots = self._extract_slots(msg)

        log.info(f"[Router] intent={intent} slots={slots}")

        return NodeOutput.parse_obj({
            "detected_intent": intent,
            **slots
        })
