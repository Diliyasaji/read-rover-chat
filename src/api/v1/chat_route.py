"""Chat API routes."""
from fastapi import APIRouter, HTTPException, status
from src.schemas.chat import ChatRequest, ChatResponse
from src.rag.pipeline import graph
from src.core.logger import get_logger
from src.utils.helpers import generate_id

logger = get_logger(__name__)
router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint that uses RAG to answer questions about books and library resources."""
    request_id = generate_id()
    logger.info(f"Processing chat request {request_id}: {request.query[:100]}...")
    
    try:
        # Validate request
        if not request.query or not request.query.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty"
            )
        
        # Process with RAG pipeline
        result = graph.invoke({
            "query": request.query.strip(),
            "context": "",
            "answer": ""
        })
        
        logger.info(f"Successfully processed chat request {request_id}")
        
        return ChatResponse(
            query=request.query,
            answer=result["answer"],
            context=result.get("context", ""),
            sources=[]  # TODO: Extract sources from context
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat processing failed for request {request_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="I apologize, but I'm experiencing technical difficulties. Please try again later."
        )
