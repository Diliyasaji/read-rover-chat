from typing import List, Optional
from src.agents.intents import UserIntent
from src.core.logger import get_logger
from src.adapters.sql_client import SQLClient
import json

log = get_logger(__name__)


class SuggestionEngine:
    
    def __init__(self, llm_client, sql_client: Optional[SQLClient] = None):
        self.llm = llm_client
        self.sql = sql_client or SQLClient()
        self._genre_cache = None
        self._popular_titles_cache = None
        self._popular_authors_cache = None
    
    def get_suggestions(
        self, 
        user_message: str,
        assistant_response: str,
        detected_intent: Optional[UserIntent] = None,
        conversation_history: Optional[List[dict]] = None,
        is_new_conversation: bool = False
    ) -> List[str]:
        try:
            context = f"""User asked: "{user_message}"
Assistant responded: "{assistant_response}"
Detected intent: {detected_intent.value if detected_intent else 'Unknown'}"""
            
            if conversation_history and len(conversation_history) > 0:
                recent = conversation_history[-4:]
                history_text = "\n".join([
                    f"{msg.get('role', 'user').capitalize()}: {msg.get('content', '')[:100]}"
                    for msg in recent
                ])
                context += f"\n\nRecent conversation:\n{history_text}"
            
            system_prompt = """You are a suggestion generator for a library chat assistant.

Generate 3-4 SHORT, contextual quick-reply suggestions for what the user might want to ask next.

Guidelines:
- Keep each suggestion under 50 characters
- Make them actionable and specific to the conversation context
- Consider what naturally follows from the current exchange
- For new conversations, suggest popular library actions
- For ongoing conversations, suggest follow-ups related to the topic
- DO NOT use emojis

Examples:
- After greeting: "Recommend me a book", "Check book availability", "How does this work?"
- After recommendation: "Is this available?", "Show me similar books", "Tell me more"
- After availability check: "When is it due?", "Find similar books", "Reserve it"

Respond ONLY with a JSON array of 3-4 strings:
["suggestion 1", "suggestion 2", "suggestion 3", "suggestion 4"]"""
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": context}
            ]
            
            resp = self.llm.chat_completion(messages, temperature=0.7, max_tokens=150)
            
            if resp.get("type") == "message":
                suggestions = json.loads(resp.get("message", "[]"))
                if isinstance(suggestions, list) and len(suggestions) >= 3:
                    return suggestions[:4]
            
            return self._get_fallback_suggestions(detected_intent, is_new_conversation)
            
        except Exception as e:
            log.warning(f"[SuggestionEngine] LLM generation failed: {e}")
            return self._get_fallback_suggestions(detected_intent, is_new_conversation)
    
    def _get_fallback_suggestions(
        self, 
        intent: Optional[UserIntent] = None,
        is_new_conversation: bool = False
    ) -> List[str]:
        if is_new_conversation:
            return [
                "Recommend me a book",
                "Check book availability",
                "Search for a title",
                "How does this work?"
            ]
        
        if intent == UserIntent.GREETING:
            return ["Browse books", "Search library", "Get recommendations", "Ask about system"]
        elif intent == UserIntent.BOOK_RECOMMENDATION:
            return ["Is it available?", "Show similar books", "Tell me more", "Find by author"]
        elif intent == UserIntent.BOOK_AVAILABILITY:
            return ["When is it due?", "Find similar books", "Show other editions", "Reserve it"]
        elif intent == UserIntent.BOOK_SEARCH:
            return ["Check availability", "Recommend similar", "Tell me more", "Find by author"]
        else:
            return ["Recommend a book", "Search for a title", "Check availability", "Ask another question"]
    
    def get_clarification_suggestions(self, missing_fields: List[str]) -> List[str]:
        if not missing_fields:
            return ["Yes, please", "No, thanks", "Tell me more", "Show examples"]
        
        try:
            if any(field in ["genre", "category", "type"] for field in missing_fields):
                return self._get_popular_genres()
            
            if "title" in missing_fields:
                return self._get_popular_titles()
            
            if "author" in missing_fields:
                return self._get_popular_authors()
            
        except Exception as e:
            log.warning(f"[SuggestionEngine] Database fetch failed for clarification: {e}")
        
        return ["Yes", "No", "Tell me more", "Show examples"]
    
    def _get_popular_genres(self) -> List[str]:
        if self._genre_cache:
            return self._genre_cache
        
        try:
            query = """
            SELECT DISTINCT TOP 4 Category 
            FROM Books 
            WHERE Category IS NOT NULL 
            ORDER BY Category
            """
            result = self.sql.execute_query(query)
            
            if result.get("type") == "success" and result.get("data"):
                genres = [row.get("Category") for row in result["data"] if row.get("Category")]
                if genres:
                    self._genre_cache = genres[:4]
                    return self._genre_cache
        except Exception as e:
            log.warning(f"Failed to fetch genres: {e}")
        
        return ["Fiction", "Non-Fiction", "Mystery", "Science"]
    
    def _get_popular_titles(self) -> List[str]:
        if self._popular_titles_cache:
            return self._popular_titles_cache
        
        try:
            query = """
            SELECT TOP 4 Title 
            FROM Books 
            WHERE Title IS NOT NULL 
            ORDER BY NEWID()
            """
            result = self.sql.execute_query(query)
            
            if result.get("type") == "success" and result.get("data"):
                titles = [row.get("Title") for row in result["data"] if row.get("Title")]
                if titles:
                    self._popular_titles_cache = titles[:4]
                    return self._popular_titles_cache
        except Exception as e:
            log.warning(f"Failed to fetch titles: {e}")
        
        return ["The Great Gatsby", "1984", "To Kill a Mockingbird", "Pride and Prejudice"]
    
    def _get_popular_authors(self) -> List[str]:
        if self._popular_authors_cache:
            return self._popular_authors_cache
        
        try:
            query = """
            SELECT DISTINCT TOP 4 Author 
            FROM Books 
            WHERE Author IS NOT NULL 
            ORDER BY NEWID()
            """
            result = self.sql.execute_query(query)
            
            if result.get("type") == "success" and result.get("data"):
                authors = [row.get("Author") for row in result["data"] if row.get("Author")]
                if authors:
                    self._popular_authors_cache = authors[:4]
                    return self._popular_authors_cache
        except Exception as e:
            log.warning(f"Failed to fetch authors: {e}")
        
        return ["J.K. Rowling", "Stephen King", "Agatha Christie", "George Orwell"]

