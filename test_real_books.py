"""Test with real book titles from database"""

import os
import sys
sys.path.append('.')

from src.agents.graph import build_graph
from src.agents.state import ChatState

def test_real_books():
    print("=== Testing with Real Book Titles ===")
    
    # Test with actual titles from database
    real_book_queries = [
        "Is The Thursday Murder Club available?",
        "Do you have 1984?",  # This should exist
        "Check availability for 12 Rules for Life",
        "How many copies of A Girl Walks Home Alone at Night are available?"
    ]
    
    try:
        graph_app = build_graph()
        
        for query in real_book_queries:
            print(f"\n--- Testing Real Query: '{query}' ---")
            
            state = ChatState(
                user_message=query,
                session_id="test_session",
                reader_id="test_user"
            )
            
            result = graph_app.run(state)
            
            print(f"Detected Intent: {getattr(result, 'detected_intent', 'None')}")
            print(f"Title Extracted: {getattr(result, 'title', 'None')}")
            print(f"SQL Results: {getattr(result, 'sql_results', 'None')}")
            print(f"Final Answer: {getattr(result, 'answer', 'None')[:100]}...")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_real_books()