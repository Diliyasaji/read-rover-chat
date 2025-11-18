"""Debug script to test book availability functionality"""

import os
import sys
sys.path.append('.')

from src.agents.graph import build_graph
from src.agents.state import ChatState

def test_book_availability():
    print("=== Book Availability Debug Test ===")
    
    # Test queries
    test_queries = [
        "Is Harry Potter available?",
        "Do you have copies of The Great Gatsby?", 
        "Check availability for 1984",
        "How many copies of 1984 are available?"
    ]
    
    try:
        # Build the graph
        print("Building graph...")
        graph_app = build_graph()
        print("Graph built successfully!")
        
        for query in test_queries:
            print(f"\n--- Testing Query: '{query}' ---")
            
            # Create initial state
            state = ChatState(
                user_message=query,
                session_id="test_session",
                reader_id="test_user"
            )
            
            # Run through the graph
            result = graph_app.run(state)
            
            # Print results
            print(f"Detected Intent: {getattr(result, 'detected_intent', 'None')}")
            print(f"Title Extracted: {getattr(result, 'title', 'None')}")
            print(f"Selected Tools: {getattr(result, 'selected_tools', 'None')}")
            print(f"SQL Results: {getattr(result, 'sql_results', 'None')}")
            print(f"Final Answer: {getattr(result, 'answer', 'None')}")
            print(f"Visited Nodes: {getattr(result, 'visited_nodes', 'None')}")
            
            if hasattr(result, 'error'):
                print(f"Error: {result.error}")
                
    except Exception as e:
        print(f"Error during test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_book_availability()