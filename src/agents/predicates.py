# src/agents/predicates.py
from agents.state import ChatState

def pred_availability(state: ChatState) -> bool:
    return state.detected_intent in ("BOOK_AVAILABILITY", "COPY_COUNT")

def pred_due(state: ChatState) -> bool:
    return state.detected_intent == "DUE_DATE"

def pred_search(state: ChatState) -> bool:
    return state.detected_intent in ("BOOK_RECOMMENDATION", "GENERAL_QUERY")
