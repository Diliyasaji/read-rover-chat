#!/usr/bin/env python3
"""Test hallucination fix and performance improvements."""

import time
from src.agents.graph import build_graph
from src.agents.state import ChatState
from src.core.cache import get_cache

def test_hallucination_fix():
    """Test that output formatter only includes books mentioned in synthesizer answer."""
    
    print("🔬 ReadRover Hallucination Fix Test")
    print("=" * 60)
    
    # Build graph
    graph = build_graph()
    
    # Test sequence that previously caused hallucination
    test_queries = [
        {
            "query": "mystery books",
            "expected_books": ["The Thursday Murder Club", "How to Kill Men and Get Away With It", "Then She Was Gone"],
            "description": "Initial mystery book request"
        },
        {
            "query": "which is the best among these",  
            "expected_books": ["Then She Was Gone", "How to Kill Men and Get Away With It"],  # Only what synthesizer mentions
            "forbidden_books": ["Secret Seven"],  # Should NOT appear
            "description": "Follow-up query that previously hallucinated"
        }
    ]
    
    conversation_history = []
    
    for i, test in enumerate(test_queries, 1):
        print(f"\n📝 Test {i}: {test['description']}")
        print(f"Query: '{test['query']}'")
        
        # Create state with conversation history
        state = ChatState(
            user_message=test["query"],
            query=test["query"],
            session_id=f"hallucination-test",
            conversation_history=conversation_history.copy()
        )
        
        # Time the execution
        start_time = time.time()
        
        try:
            result_state = graph.run(state)
            
            end_time = time.time()
            execution_time = end_time - start_time
            
            # Check response
            answer = getattr(result_state, 'answer', '')
            formatted_response = getattr(result_state, 'formatted_response', {})
            
            print(f"⏱️  Execution time: {execution_time:.2f}s")
            print(f"Answer: {answer[:100]}...")
            
            # Check for hallucination
            if 'formatted_response' in vars(result_state) and result_state.formatted_response:
                books_in_response = result_state.formatted_response.get('books', [])
                book_titles = [book.get('title', '') for book in books_in_response]
                
                print(f"Books in response: {book_titles}")
                
                # Check forbidden books
                if 'forbidden_books' in test:
                    found_forbidden = [title for title in book_titles if title in test['forbidden_books']]
                    if found_forbidden:
                        print(f"❌ HALLUCINATION DETECTED: Found forbidden books: {found_forbidden}")
                    else:
                        print("✅ NO HALLUCINATION: Forbidden books not present")
                
                # Check if response only includes mentioned books
                words_in_answer = answer.lower()
                mentioned_books = []
                for title in book_titles:
                    if title.lower() in words_in_answer:
                        mentioned_books.append(title)
                
                if len(mentioned_books) == len(book_titles):
                    print("✅ CONSISTENCY: All books in response are mentioned in answer")
                else:
                    print(f"⚠️  INCONSISTENCY: {len(book_titles) - len(mentioned_books)} books not mentioned in answer")
            
            # Add to conversation history
            conversation_history.extend([
                {"role": "user", "content": test["query"]},
                {"role": "assistant", "content": answer}
            ])
            
            # Performance check
            if execution_time < 5.0:
                print("✅ PERFORMANCE: Fast response")
            elif execution_time < 10.0:
                print("⚠️  PERFORMANCE: Moderate response time")
            else:
                print("❌ PERFORMANCE: Slow response")
                
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("-" * 60)
    
    # Test caching
    print(f"\n💾 Cache Statistics:")
    cache_stats = get_cache().stats()
    for key, value in cache_stats.items():
        print(f"  {key}: {value}")

def test_performance_improvements():
    """Test that common queries are now faster with optimizations."""
    
    print("\n🚀 Performance Improvement Test")
    print("=" * 60)
    
    graph = build_graph()
    
    fast_queries = [
        "hello",
        "hi there", 
        "what's the weather",  # Should be blocked fast
        "i won the lottery",   # Should be blocked fast
    ]
    
    for query in fast_queries:
        state = ChatState(
            user_message=query,
            query=query, 
            session_id="perf-test"
        )
        
        start_time = time.time()
        
        try:
            result_state = graph.run(state)
            end_time = time.time()
            execution_time = end_time - start_time
            
            answer = getattr(result_state, 'answer', '')
            
            print(f"Query: '{query}'")
            print(f"Time: {execution_time:.2f}s")
            print(f"Answer: {answer[:60]}...")
            
            if execution_time < 3.0:
                print("✅ FAST")
            elif execution_time < 6.0:
                print("⚠️  MODERATE") 
            else:
                print("❌ SLOW")
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("-" * 30)

if __name__ == "__main__":
    test_hallucination_fix()
    test_performance_improvements()