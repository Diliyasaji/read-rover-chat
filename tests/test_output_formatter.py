"""
Test script for Output Formatter Node (Jino's Assignment)
"""
from src.agents.state import ChatState
from src.agents.nodes.output_formatter import OutputFormatterNode
from src.agents.intents import UserIntent

def test_output_formatter():
    """Test the output formatter with various scenarios"""
    
    formatter = OutputFormatterNode()
    
    # Test 1: Book Recommendation formatting
    print("\n" + "="*60)
    print("TEST 1: Book Recommendation Formatting")
    print("="*60)
    
    state = ChatState(
        user_message="recommend me horror books",
        detected_intent=UserIntent.BOOK_RECOMMENDATION,
        answer="Here are some horror books: The Shining, It, The Exorcist",
        tool_results=[
            {"vector_search": {"results": [
                {"metadata": {"title": "The Shining", "author": "Stephen King"}},
                {"metadata": {"title": "It", "author": "Stephen King"}},
            ]}}
        ]
    )
    
    result = formatter.process(state)
    print(f"Formatted Response: {result.formatted_response}")
    print(f"Valid: {result.response_format_valid}")
    print(f"Retry Count: {result.format_retry_count}")
    
    # Test 2: Book Availability formatting
    print("\n" + "="*60)
    print("TEST 2: Book Availability Formatting")
    print("="*60)
    
    state2 = ChatState(
        user_message="is Harry Potter available?",
        detected_intent=UserIntent.BOOK_AVAILABILITY,
        title="Harry Potter",
        answer="Yes, Harry Potter is available. We have 3 copies.",
        tool_results=[
            {"sql_get_availability": {"available_count": 3, "total_count": 5}}
        ]
    )
    
    result2 = formatter.process(state2)
    print(f"Formatted Response: {result2.formatted_response}")
    print(f"Valid: {result2.response_format_valid}")
    
    # Test 3: Invalid response (should retry)
    print("\n" + "="*60)
    print("TEST 3: Invalid Response (Retry Test)")
    print("="*60)
    
    state3 = ChatState(
        user_message="test query",
        detected_intent=UserIntent.GENERAL_QUERY,
        answer="This is a malformed response without proper structure",
        tool_results=[]
    )
    
    result3 = formatter.process(state3)
    print(f"Formatted Response: {result3.formatted_response}")
    print(f"Valid: {result3.response_format_valid}")
    print(f"Retry Count: {result3.format_retry_count}")
    
    print("\n" + "="*60)
    print("✅ All Output Formatter tests complete!")
    print("="*60)

if __name__ == "__main__":
    test_output_formatter()
