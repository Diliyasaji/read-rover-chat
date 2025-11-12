import sys
import os
# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from src.api.v1.chat_route import router as chat_router
from src.api.v1.health import router as health_router

app = FastAPI(title="ReadRover Chat Service", description="WebSocket-enabled RAG chat service")

app.include_router(health_router, prefix="/v1")
app.include_router(chat_router, prefix="/v1")

# Debug: Print all routes on startup
@app.on_event("startup")
async def startup_event():
    print("🚀 ReadRover Chat Service Started!")
    print("Available routes:")
    for route in app.routes:
        print(f"  {route.methods if hasattr(route, 'methods') else 'WS'} {route.path}")
    print("WebSocket endpoint: ws://127.0.0.1:8000/v1/chat/ws")
    print("Test page: http://127.0.0.1:8000/test")

# Serve the WebSocket test page
@app.get("/", response_class=HTMLResponse)
async def get_test_page():
    """Serve the WebSocket test page"""
    try:
        with open("websocket_test.html", "r") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    except FileNotFoundError:
        return HTMLResponse(content="<h1>WebSocket Test Page Not Found</h1><p>Please check that websocket_test.html exists in the root directory.</p>", status_code=404)

@app.get("/test", response_class=HTMLResponse)
async def get_test_page_alt():
    """Alternative route for the WebSocket test page"""
    try:
        with open("websocket_test.html", "r") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    except FileNotFoundError:
        return HTMLResponse(content="<h1>WebSocket Test Page Not Found</h1><p>Please check that websocket_test.html exists in the root directory.</p>", status_code=404)
