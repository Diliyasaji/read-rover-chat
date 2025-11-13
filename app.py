# app.py
import os
import sys
from fastapi import FastAPI

# ensure src is importable for local dev
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Import routers from package
from src.api.v1.chat_route import router as chat_router
from src.api.v1.health import router as health_router

app = FastAPI(title="ReadRover Chat Service")

# Register routers at /v1
app.include_router(health_router, prefix="/v1")
app.include_router(chat_router, prefix="/v1")
