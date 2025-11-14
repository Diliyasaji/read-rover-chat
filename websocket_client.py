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
                query = input("\nYou: ").strip()

                if query.lower() in ["quit", "exit", "q"]:
                    print("Exiting client...")
                    break

                if not query:
                    continue

                # Send the query
                await websocket.send(json.dumps({"query": query}))
                print("Assistant:", end=" ", flush=True)

                while True:
                    try:
                        msg = await websocket.recv()
                    except websockets.exceptions.ConnectionClosed:
                        print("\n❌ Connection closed by server")
                        return

                    data = json.loads(msg)

                    if data["type"] == "chunk":
                        print(data["content"], end="", flush=True)

                    elif data["type"] == "complete":
                        print("\n✔ Response complete\n")
                        break

                    elif data["type"] == "error":
                        print(f"\n❌ Error: {data['message']}")
                        break

                    # ignore unexpected WS messages
                    else:
                        pass

    except Exception as e:
        print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    try:
        asyncio.run(chat_client())
    except KeyboardInterrupt:
        print("\nGoodbye!")
