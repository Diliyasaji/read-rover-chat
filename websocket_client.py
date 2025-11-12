#!/usr/bin/env python3
"""
Simple WebSocket client for testing the ReadRover Chat Service
"""
import asyncio
import websockets
import json

async def chat_client():
    uri = "ws://localhost:8000/v1/chat/ws"
    
    try:
        async with websockets.connect(uri) as websocket:
            print("Connected to ReadRover Chat Service")
            print("Type your questions (or 'quit' to exit):")
            
            while True:
                # Get user input
                query = input("\nYou: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not query:
                    continue
                
                # Send query to server
                await websocket.send(json.dumps({"query": query}))
                print("Assistant: ", end="", flush=True)
                
                # Receive streaming response
                full_response = ""
                async for message in websocket:
                    data = json.loads(message)
                    
                    if data["type"] == "chunk":
                        print(data["content"], end="", flush=True)
                        full_response = data["full_response"]
                    elif data["type"] == "complete":
                        print("\n")
                        break
                    elif data["type"] == "error":
                        print(f"\nError: {data['message']}")
                        break
                        
    except websockets.exceptions.ConnectionClosed:
        print("Connection closed by server")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    try:
        asyncio.run(chat_client())
    except KeyboardInterrupt:
        print("\nGoodbye!")