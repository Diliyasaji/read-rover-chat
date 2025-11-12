from fastapi import APIRouter, HTTPException
from src.schemas.chat import ChatRequest, ChatResponse
from src.rag.pipeline import graph

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint that uses RAG to answer questions."""
    try:
        # Execute the RAG pipeline
        result = graph.invoke({
            "query": request.query,
            "context": "",
            "answer": ""
        })
        
        return ChatResponse(
            query=request.query,
            answer=result["answer"],
            context=result["context"],
            sources=[]  # You can extract sources from context if needed
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")
