import sys
import os

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from src.api.v1.chat_route import router as chat_router
from src.api.v1.health import router as health_router
from src.core.logger import get_logger

logger = get_logger(__name__)
app = FastAPI(title="ReadRover Chat Service", description="WebSocket-enabled RAG chat service")

app.include_router(health_router, prefix="/v1")
app.include_router(chat_router, prefix="/v1")

@app.on_event("startup")
async def startup_event():
    print("🚀 ReadRover Chat Service Started!")
    print("Available routes:")
    for route in app.routes:
        print(f"  {route.methods if hasattr(route, 'methods') else 'WS'} {route.path}")


def load_test_page():
    try:
        with open("websocket_test.html", "r") as f:
            return HTMLResponse(f.read(), status_code=200)
    except FileNotFoundError:
        return HTMLResponse(
            "<h1>WebSocket Test Page Not Found</h1>"
            "<p>Please place websocket_test.html in project root.</p>",
            status_code=404
        )


@app.get("/", response_class=HTMLResponse)
async def page_root():
    return load_test_page()

@app.get("/test", response_class=HTMLResponse)
async def page_test():
    return load_test_page()
