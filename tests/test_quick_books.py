#!/usr/bin/env python3
"""Quick test of output formatter fix."""

from src.agents.graph import build_graph
from src.agents.state import ChatState

def test_book_count():
    """Test that output formatter includes all books mentioned by synthesizer."""
    
    print("🧪 Quick Book Count Test")
    print("=" * 40)
    
    # Build graph
    graph = build_graph()
    
    # Test technology books query
    state = ChatState(
        user_message="technology books",
        query="technology books", 
        session_id="quick-test"
    )
    
    print("Query: 'technology books'")
    print("Testing if all synthesizer books are included...")
    
    try:
        result_state = graph.run(state)
        
        answer = getattr(result_state, 'answer', '')
        formatted_response = getattr(result_state, 'formatted_response', {})
        
        print(f"\nSynthesizer answer (first 200 chars):")
        print(f"{answer[:200]}...")
        
        if formatted_response and 'books' in formatted_response:
            books = formatted_response['books']
            print(f"\nBooks in formatted response: {len(books)}")
            
            for i, book in enumerate(books, 1):
                title = book.get('title', 'Unknown')
                print(f"  {i}. {title}")
            
            # Count books mentioned in synthesizer answer
            book_markers = answer.count('**') // 2  # Count pairs of ** markers
            numbered_items = sum(1 for i in range(1, 10) if f"{i}. **" in answer)
            
            print(f"\nAnalysis:")
            print(f"  Numbered items in answer: {numbered_items}")
            print(f"  Books in formatted response: {len(books)}")
            
            if len(books) == numbered_items:
                print("✅ CORRECT: All synthesizer books included")
            else:
                print("❌ MISMATCH: Book count doesn't match")
                
        else:
            print("❌ No formatted response found")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_book_count()