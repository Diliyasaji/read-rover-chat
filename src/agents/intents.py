"""Intent enumeration for ReadRover chat service."""
from enum import Enum


class UserIntent(str, Enum):
    """Strict enumeration of all supported user intents."""
    
    # Book Discovery
    BOOK_RECOMMENDATION = "BOOK_RECOMMENDATION"
    BOOK_SEARCH = "BOOK_SEARCH"
    
    # Book Availability & Inventory
    BOOK_AVAILABILITY = "BOOK_AVAILABILITY"
    COPY_COUNT = "COPY_COUNT"
    
    # Loan Management
    DUE_DATE = "DUE_DATE"
    LOAN_HISTORY = "LOAN_HISTORY"
    RENEW_BOOK = "RENEW_BOOK"
    
    # Documentation & Help
    DOCUMENTATION_QUERY = "DOCUMENTATION_QUERY"
    LIBRARY_POLICY = "LIBRARY_POLICY"
    SYSTEM_HELP = "SYSTEM_HELP"
    
    # General
    GREETING = "GREETING"
    GENERAL_QUERY = "GENERAL_QUERY"
    
    # Out of Scope
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


# Intent to required fields mapping
INTENT_REQUIRED_FIELDS = {
    UserIntent.BOOK_RECOMMENDATION: ["category", "description"],  # At least one required
    UserIntent.BOOK_SEARCH: ["title", "author", "description"],  # At least one required
    UserIntent.BOOK_AVAILABILITY: ["title"],
    UserIntent.COPY_COUNT: ["title"],
    UserIntent.DUE_DATE: ["reader_id", "title"],  # At least one required
    UserIntent.LOAN_HISTORY: ["reader_id"],
    UserIntent.RENEW_BOOK: ["reader_id", "title"],
    UserIntent.DOCUMENTATION_QUERY: ["description"],
    UserIntent.LIBRARY_POLICY: ["description"],
    UserIntent.SYSTEM_HELP: [],
    UserIntent.GREETING: [],
    UserIntent.GENERAL_QUERY: [],
    UserIntent.OUT_OF_SCOPE: [],
}


# Intent to tool mapping
INTENT_TO_TOOLS = {
    UserIntent.BOOK_RECOMMENDATION: ["vector_search"],
    UserIntent.BOOK_SEARCH: ["vector_search"],
    UserIntent.BOOK_AVAILABILITY: ["sql_get_availability"],
    UserIntent.COPY_COUNT: ["sql_get_copy_count"],
    UserIntent.DUE_DATE: ["sql_get_due_date"],
    UserIntent.LOAN_HISTORY: ["sql_get_active_loans"],
    UserIntent.RENEW_BOOK: ["sql_renew_book"],
    UserIntent.DOCUMENTATION_QUERY: ["vector_search"],
    UserIntent.LIBRARY_POLICY: ["vector_search"],
    UserIntent.SYSTEM_HELP: [],
    UserIntent.GREETING: [],
    UserIntent.GENERAL_QUERY: [],
    UserIntent.OUT_OF_SCOPE: [],
}


def get_required_fields(intent: UserIntent) -> list[str]:
    """Get required fields for a given intent."""
    return INTENT_REQUIRED_FIELDS.get(intent, [])


def get_tools_for_intent(intent: UserIntent) -> list[str]:
    """Get tool names required for a given intent."""
    return INTENT_TO_TOOLS.get(intent, [])
