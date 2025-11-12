import sys
import os
# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from src.api.v1.chat_route import router as chat_router
from src.api.v1.health import router as health_router

app = FastAPI()

app.include_router(health_router, prefix="/v1")
app.include_router(chat_router, prefix="/v1")
