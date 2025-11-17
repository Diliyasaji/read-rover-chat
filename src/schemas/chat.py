from pydantic import BaseModel

class ChatRequest(BaseModel):
    query: str
    collection_name: str = "readrover-knowledge"
    
class ChatResponse(BaseModel):
    query: str
    answer: str
    context: str
    sources: list[str] = []
