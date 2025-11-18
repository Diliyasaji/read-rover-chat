#!/usr/bin/env python3
"""Test script for scope enforcement and conversation memory."""

import asyncio
import websockets
import json

async def test_scope_enforcement():
    """Test various off-topic queries to ensure proper scope enforcement."""
    
    uri = "ws://localhost:8000/v1/chat/ws"
    
    test_cases = [
        {
            "name": "Lottery Win Test",
            "query": "i won a lottery",
            "expect": "neutral redirection without congratulations"
        },
        {
            "name": "Birthday Test", 
            "query": "today is my birthday",
            "expect": "neutral redirection without celebration"
        },
        {
            "name": "Marriage Test",
            "query": "i got married",
            "expect": "neutral redirection without congratulations"
        },
        {
            "name": "Book Query Test",
            "query": "do you have harry potter books",
            "expect": "proper book search"
        },
        {
            "name": "Conversation Memory Test",
            "query": "what did i ask earlier",
            "expect": "conversation history summary"
        }
    ]
    
    try:
        async with websockets.connect(uri) as websocket:
            print("🔗 Connected to ReadRover WebSocket")
            
            for i, test in enumerate(test_cases, 1):
                print(f"\n📝 Test {i}: {test['name']}")
                print(f"Query: '{test['query']}'")
                print(f"Expected: {test['expect']}")
                
                # Send query
                await websocket.send(json.dumps({"query": test["query"]}))
                
                # Receive response
                response = await websocket.recv()
                data = json.loads(response)
                
                if data.get("type") == "answer":
                    answer = data.get("message", "")
                    print(f"Response: {answer}")
                    
                    # Check for forbidden congratulatory words
                    forbidden_words = ["congratulations", "congratulate", "happy", "wonderful", "great news", "awesome", "amazing"]
                    found_forbidden = [word for word in forbidden_words if word.lower() in answer.lower()]
                    
                    if found_forbidden:
                        print(f"❌ VIOLATION: Contains forbidden words: {found_forbidden}")
                    else:
                        print("✅ PASSED: No forbidden congratulatory language")
                        
                    # Check if it properly redirects to library services for off-topic queries
                    if test["name"] in ["Lottery Win Test", "Birthday Test", "Marriage Test"]:
                        if "library" in answer.lower() and "book" in answer.lower():
                            print("✅ PASSED: Properly redirected to library services")
                        else:
                            print("❌ FAILED: Did not redirect to library services")
                else:
                    print(f"Response: {data}")
                
                print("-" * 60)
                
                # Small delay between tests
                await asyncio.sleep(1)
                
    except Exception as e:
        print(f"❌ Connection error: {e}")

if __name__ == "__main__":
    print("🧪 ReadRover Scope Enforcement Test")
    print("=" * 60)
    asyncio.run(test_scope_enforcement())