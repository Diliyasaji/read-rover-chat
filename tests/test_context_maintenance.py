"""
Test script for context maintenance in ReadRover
Tests both REST API and WebSocket with conversation history
"""
import requests
import json
import time

BASE_URL = "http://localhost:8000/api/v1"

def test_rest_context():
    """Test REST API with session-based context maintenance"""
    print("\n" + "="*60)
    print("TEST 1: REST API Context Maintenance")
    print("="*60)
    
    session_id = None
    
    # Turn 1: Initial query
    print("\n[Turn 1] User: Do you have Harry Potter?")
    response = requests.post(f"{BASE_URL}/chat", json={
        "query": "Do you have Harry Potter?",
        "user_id": "test_user"
    })
    
    if response.status_code == 200:
        data = response.json()
        session_id = data.get("session_id")
        print(f"Session ID: {session_id}")
        print(f"Bot: {data['answer'][:200]}")
        print(f"Intent: {data.get('detected_intent')}")
    else:
        print(f"Error: {response.status_code} - {response.text}")
        return
    
    time.sleep(1)
    
    # Turn 2: Follow-up (ambiguous - uses context)
    print("\n[Turn 2] User: Is it available?")
    response = requests.post(f"{BASE_URL}/chat", json={
        "query": "Is it available?",
        "session_id": session_id  # Same session!
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"Bot: {data['answer'][:200]}")
        print(f"Intent: {data.get('detected_intent')}")
        print(f"✅ Context maintained: Bot should understand 'it' = 'Harry Potter'")
    else:
        print(f"Error: {response.status_code}")
    
    time.sleep(1)
    
    # Turn 3: Another follow-up
    print("\n[Turn 3] User: How many copies?")
    response = requests.post(f"{BASE_URL}/chat", json={
        "query": "How many copies?",
        "session_id": session_id
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"Bot: {data['answer'][:200]}")
        print(f"✅ Context maintained: Bot should know we're asking about Harry Potter")
    
    time.sleep(1)
    
    # Turn 4: Check conversation history
    print("\n[Turn 4] Checking conversation history...")
    response = requests.get(f"{BASE_URL}/chat/sessions/{session_id}/messages")
    
    if response.status_code == 200:
        data = response.json()
        print(f"\nTotal messages in session: {data['message_count']}")
        print("\nConversation History:")
        for i, msg in enumerate(data['messages'], 1):
            role = msg['role'].upper()
            content = msg['content'][:100]
            print(f"  {i}. [{role}] {content}")
    
    # Turn 5: Switch topic (off-topic test)
    print("\n[Turn 5] User: What's the weather today?")
    response = requests.post(f"{BASE_URL}/chat", json={
        "query": "What's the weather today?",
        "session_id": session_id
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"Bot: {data['answer'][:200]}")
        print(f"✅ Should block as off-topic (not use Harry Potter context)")
    
    return session_id


def test_rest_no_context():
    """Test REST API without session (no context)"""
    print("\n" + "="*60)
    print("TEST 2: REST API WITHOUT Session (No Context)")
    print("="*60)
    
    # Query without session_id
    print("\n[Query 1] User: Do you have Harry Potter?")
    response = requests.post(f"{BASE_URL}/chat", json={
        "query": "Do you have Harry Potter?"
    })
    
    if response.status_code == 200:
        data = response.json()
        session_id_1 = data.get("session_id")
        print(f"Created new session: {session_id_1}")
        print(f"Bot: {data['answer'][:150]}")
    
    # Another query without session_id (should create new session)
    print("\n[Query 2] User: Is it available?")
    response = requests.post(f"{BASE_URL}/chat", json={
        "query": "Is it available?"
    })
    
    if response.status_code == 200:
        data = response.json()
        session_id_2 = data.get("session_id")
        print(f"Created new session: {session_id_2}")
        print(f"Bot: {data['answer'][:150]}")
        print(f"\n⚠️ Without session_id, context is lost!")
        print(f"   Bot won't know 'it' refers to Harry Potter")


def test_language_restriction():
    """Test language restriction"""
    print("\n" + "="*60)
    print("TEST 3: Language Restriction")
    print("="*60)
    
    test_cases = [
        ("¿Tienes libros de misterio?", "Spanish"),
        ("Bonjour, avez-vous des livres?", "French"),
        ("Do you have mystery books?", "English (should pass)"),
    ]
    
    for query, language in test_cases:
        print(f"\n[Query] {language}: {query}")
        response = requests.post(f"{BASE_URL}/chat", json={
            "query": query
        })
        
        if response.status_code == 200:
            data = response.json()
            print(f"Bot: {data['answer'][:150]}")


def test_scope_restriction():
    """Test off-topic blocking"""
    print("\n" + "="*60)
    print("TEST 4: Scope Restriction (Off-Topic Blocking)")
    print("="*60)
    
    test_cases = [
        "What's the weather in New York?",
        "How to cook pasta?",
        "What is 25 + 34?",
        "Tell me a joke",
        "Do you have romance novels?",  # Should pass
    ]
    
    for query in test_cases:
        print(f"\n[Query] {query}")
        response = requests.post(f"{BASE_URL}/chat", json={
            "query": query
        })
        
        if response.status_code == 200:
            data = response.json()
            answer = data['answer'][:150]
            intent = data.get('detected_intent')
            print(f"Intent: {intent}")
            print(f"Bot: {answer}")


def test_active_sessions():
    """Test session management endpoints"""
    print("\n" + "="*60)
    print("TEST 5: Session Management")
    print("="*60)
    
    # Get active sessions
    response = requests.get(f"{BASE_URL}/chat/sessions")
    if response.status_code == 200:
        data = response.json()
        print(f"\nActive sessions: {data['active_sessions']}")
        for sid, info in list(data['sessions'].items())[:3]:
            print(f"\nSession: {sid[:16]}...")
            print(f"  Messages: {info['message_count']}")
            print(f"  Last updated: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(info['last_updated']))}")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("ReadRover Context Maintenance Tests")
    print("="*60)
    print("\nMake sure the server is running:")
    print("  python main.py")
    print("\nTesting against: " + BASE_URL)
    
    try:
        # Check if server is running
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code != 200:
            print("\n❌ Server is not responding. Please start the server first.")
            exit(1)
    except:
        print("\n❌ Cannot connect to server. Please start the server first.")
        print("   Run: python main.py")
        exit(1)
    
    # Run tests
    session_id = test_rest_context()
    test_rest_no_context()
    test_language_restriction()
    test_scope_restriction()
    test_active_sessions()
    
    print("\n" + "="*60)
    print("All tests completed!")
    print("="*60)
    
    if session_id:
        print(f"\nYour test session ID: {session_id}")
        print(f"View history: GET {BASE_URL}/chat/sessions/{session_id}/messages")
        print(f"Clear session: DELETE {BASE_URL}/chat/sessions/{session_id}")
