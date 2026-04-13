from fastapi import APIRouter
from loguru import logger
from .schemas import QueryRequest, QueryResponse, SourceAttribution, SourceType
from orchestration.pipeline import orchestration_pipeline 

api_router = APIRouter()

@api_router.post("/query", response_model=QueryResponse, tags=["Agentic RAG"])
async def process_query(request: QueryRequest):
    """
    Submits a query to the MCP-Powered Agentic RAG pipeline.
    """
    logger.info(f"Received query: {request.query} | Session: {request.session_id}")
    
    initial_state = {
        "query": request.query, 
        "sources": [], 
        "answer": "",
        "web_fallback_triggered": False
    }
    
    try:
        logger.info("Triggering LangGraph Orchestration...")
        final_state = await orchestration_pipeline.ainvoke(initial_state)
        logger.success("LangGraph Orchestration Complete!")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        return QueryResponse(answer=f"Error: {e}", sources=[], tools_used=[])
    
    return QueryResponse(
        answer=final_state.get("answer", "No answer generated."),
        sources=final_state.get("sources", []),
        tools_used=["orchestration_pipeline"]
    )
