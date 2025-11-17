"""
WebSocket Test Client for ReadRover
Tests WebSocket connection and context maintenance
"""
import asyncio
import websockets
import json
import sys

WS_URL = "ws://localhost:8000/api/v1/chat/ws"

async def test_websocket_context():
    """Test WebSocket with conversation context"""
    print("\n" + "="*60)
    print("WebSocket Context Maintenance Test")
    print("="*60)
    
    try:
        async with websockets.connect(WS_URL) as websocket:
            print("\n✅ Connected to WebSocket")
            
            # Receive session_started message
            message = await websocket.recv()
            data = json.loads(message)
            print(f"\n[Server] {data['type']}: {data.get('message', '')}")
            session_id = data.get('session_id')
            print(f"Session ID: {session_id}")
            
            # Receive welcome message
            message = await websocket.recv()
            data = json.loads(message)
            print(f"\n[Bot] {data.get('content', '')}")
            
            # Test conversation flow
            test_queries = [
                "Do you have Harry Potter?",
                "Is it available?",  # Should understand "it" = Harry Potter
                "How many copies?",  # Should maintain context
                "What's the weather?",  # Should block as off-topic
            ]
            
            for i, query in enumerate(test_queries, 1):
                print(f"\n{'='*60}")
                print(f"Turn {i}")
                print(f"{'='*60}")
                print(f"[You] {query}")
                
                # Send query
                await websocket.send(json.dumps({
                    "query": query
                }))
                
                # Receive acknowledgment
                message = await websocket.recv()
                data = json.loads(message)
                if data['type'] == 'query_received':
                    print("[Server] Query received")
                
                # Receive response
                message = await websocket.recv()
                data = json.loads(message)
                
                if data['type'] == 'response':
                    print(f"\n[Bot] {data['answer'][:300]}")
                    print(f"\nIntent: {data.get('detected_intent')}")
                    print(f"Guardrail Passed: {data.get('guardrail_passed')}")
                    if not data.get('guardrail_passed'):
                        print(f"Reason: {data.get('guardrail_reason')}")
                elif data['type'] == 'error':
                    print(f"\n❌ Error: {data['message']}")
                
                # Wait a bit between queries
                await asyncio.sleep(1)
            
            print(f"\n\n{'='*60}")
            print("✅ WebSocket test completed successfully!")
            print(f"{'='*60}")
            
    except websockets.exceptions.WebSocketException as e:
        print(f"\n❌ WebSocket error: {e}")
        print("\nMake sure the server is running:")
        print("  python main.py")
    except Exception as e:
        print(f"\n❌ Error: {e}")


async def interactive_websocket():
    """Interactive WebSocket chat"""
    print("\n" + "="*60)
    print("Interactive WebSocket Chat")
    print("="*60)
    print("Type 'quit' or 'exit' to end the session\n")
    
    try:
        async with websockets.connect(WS_URL) as websocket:
            print("✅ Connected to ReadRover\n")
            
            # Receive session_started
            message = await websocket.recv()
            data = json.loads(message)
            session_id = data.get('session_id')
            print(f"Session ID: {session_id[:16]}...\n")
            
            # Receive welcome
            message = await websocket.recv()
            data = json.loads(message)
            print(f"[Bot] {data.get('content', '')}\n")
            
            while True:
                # Get user input
                query = input("[You] ").strip()
                
                if query.lower() in ['quit', 'exit']:
                    print("\n👋 Goodbye!")
                    break
                
                if not query:
                    continue
                
                # Send query
                await websocket.send(json.dumps({"query": query}))
                
                # Receive acknowledgment
                message = await websocket.recv()
                
                # Receive response
                message = await websocket.recv()
                data = json.loads(message)
                
                if data['type'] == 'response':
                    print(f"\n[Bot] {data['answer']}\n")
                elif data['type'] == 'error':
                    print(f"\n❌ Error: {data['message']}\n")
                    
    except websockets.exceptions.WebSocketException as e:
        print(f"\n❌ WebSocket error: {e}")
    except KeyboardInterrupt:
        print("\n\n👋 Chat ended")
    except Exception as e:
        print(f"\n❌ Error: {e}")


async def test_websocket_reconnect():
    """Test WebSocket reconnection with different sessions"""
    print("\n" + "="*60)
    print("WebSocket Reconnection Test")
    print("="*60)
    
    # Connection 1
    print("\n[Connection 1]")
    async with websockets.connect(WS_URL) as websocket:
        await websocket.recv()  # session_started
        session1 = json.loads(await websocket.recv())
        print(f"Session 1: {session1}")
        
        await websocket.send(json.dumps({"query": "Do you have Harry Potter?"}))
        await websocket.recv()  # ack
        response = json.loads(await websocket.recv())
        print(f"Bot: {response['answer'][:100]}")
    
    print("\n[Connection closed]")
    await asyncio.sleep(1)
    
    # Connection 2 (new session - no context)
    print("\n[Connection 2 - New Session]")
    async with websockets.connect(WS_URL) as websocket:
        await websocket.recv()  # session_started
        session2 = json.loads(await websocket.recv())
        print(f"Session 2: {session2}")
        
        # This won't have context from previous connection
        await websocket.send(json.dumps({"query": "Is it available?"}))
        await websocket.recv()  # ack
        response = json.loads(await websocket.recv())
        print(f"Bot: {response['answer'][:100]}")
        print("\n⚠️ New connection = new session = no context from previous")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        asyncio.run(interactive_websocket())
    elif len(sys.argv) > 1 and sys.argv[1] == "reconnect":
        asyncio.run(test_websocket_reconnect())
    else:
        asyncio.run(test_websocket_context())


if __name__ == "__main__":
    print("\n" + "="*60)
    print("ReadRover WebSocket Test Client")
    print("="*60)
    print("\nUsage:")
    print("  python tests/test_websocket.py              # Run automated test")
    print("  python tests/test_websocket.py interactive  # Interactive chat")
    print("  python tests/test_websocket.py reconnect    # Test reconnection")
    print("\nMake sure the server is running:")
    print("  python main.py")
    print("="*60)
    
    main()
