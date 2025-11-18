"""Test with books we know exist in database"""

import os
import sys
sys.path.append('.')

from src.agents.graph import build_graph
from src.agents.state import ChatState

def test_existing_books():
    print("=== Testing with Books That Exist in Database ===")
    
    # Use exact book titles that we know exist
    existing_book_queries = [
        "Is The Thursday Murder Club available?",
        "Do you have 1984?",  
        "How many copies of The Thursday Murder Club are available?",
        "Check availability for 1984"
    ]
    
    try:
        graph_app = build_graph()
        
        for query in existing_book_queries:
            print(f"\n--- Testing Existing Book Query: '{query}' ---")
            
            state = ChatState(
                user_message=query,
                session_id="test_session", 
                reader_id="test_user"
            )
            
            result = graph_app.run(state)
            
            print(f"Detected Intent: {getattr(result, 'detected_intent', 'None')}")
            print(f"Title Extracted: '{getattr(result, 'title', 'None')}'")
            
            # Get the SQL results to see actual numbers
            sql_results = getattr(result, 'sql_results', {})
            print(f"SQL Results: {sql_results}")
            
            if sql_results:
                for tool_name, tool_result in sql_results.items():
                    if 'available_count' in tool_result:
                        print(f"  {tool_name}: {tool_result['available_count']}/{tool_result['total_count']} available")
                    elif 'available_copies' in tool_result:
                        print(f"  {tool_name}: {tool_result['available_copies']}/{tool_result['total_copies']} available")
            
            answer = getattr(result, 'answer', 'No answer')[:100]
            print(f"Final Answer: {answer}...")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_existing_books()