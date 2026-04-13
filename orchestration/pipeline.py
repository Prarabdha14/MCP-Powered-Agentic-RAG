from typing import TypedDict, List, Annotated
import operator
from loguru import logger
from langgraph.graph import StateGraph, END
from api.schemas import SourceAttribution
from mcp.servers.web_search.service import WebSearchService
from mcp.servers.vector_search.service import VectorSearchService

web_search_client = WebSearchService(max_results=3)
vector_db_client = VectorSearchService(n_results=2)

class RagState(TypedDict):
    """The graph state holding data as it flows through our orchestration."""
    query: str
    sources: Annotated[List[SourceAttribution], operator.add] 
    answer: str
    web_fallback_triggered: bool

async def node_vector_search(state: RagState):
    """Hits the local vector database first."""
    query = state.get("query", "")
    logger.info(f"--> NODE: Vector Search (query: {query})")
    
    real_sources = vector_db_client.search(query)
    
    if real_sources:
        logger.success(f"Found {len(real_sources)} internal documents matching query!")
        
    return {"sources": real_sources}


async def node_evaluate_confidence(state: RagState):
    """Decides if the vector search found enough information."""
    logger.info("--> NODE: Evaluate Confidence")
    
    # If the vector DB found at least 1 document, we DO NOT need the web!
    sources_found = len(state.get("sources", []))
    
    if sources_found > 0:
        logger.info(f"Confidence HIGH. Found {sources_found} internal documents.")
        return {"web_fallback_triggered": False}
    else:
        logger.warning("Confidence LOW. Triggering Web Search Fallback.")
        return {"web_fallback_triggered": True}

async def node_web_search(state: RagState):
    """Hits the live internet using our web_search service."""
    logger.info("--> NODE: Web Search Fallback Triggered")
    
    query = state.get("query", "")
    try:
        real_sources = web_search_client.search(query)
        logger.success(f"Found {len(real_sources)} sources from live web search!")
    except Exception as e:
        logger.error(f"Web search failed in graph orchestration: {e}")
        real_sources = []
    
    return {"sources": real_sources}

async def node_generate_answer(state: RagState):
    """Passes the collected sources to the LLM to write the final answer."""
    logger.info("--> NODE: Generate LLM Answer")
    
    query = state.get("query", "")
    sources = state.get("sources", [])
    
    try:
        from core_agent.agent import generate_rag_answer
        from core_agent.prompts import QA_SYSTEM_PROMPT
        
        real_answer = generate_rag_answer(query, sources, QA_SYSTEM_PROMPT)
    except Exception as e:
        logger.error(f"LLM Generation failed: {e}")
        real_answer = "Failed to generate an answer. Check your Mistral API Keys!"
        
    return {"answer": real_answer}

def route_after_evaluation(state: RagState) -> str:
    """Decides the next node based on the confidence evaluation."""
    logger.info("--> ROUTER: Deciding next step...")
    
    if state.get("web_fallback_triggered", False):
        logger.warning("Confidence is low OR no data found! Routing to Web Search.")
        return "web_search"
    
    logger.success("Vector data was sufficient! Bypassing web search.")
    return "generate_answer"
graph_builder = StateGraph(RagState)

graph_builder.add_node("vector_search", node_vector_search)
graph_builder.add_node("evaluate_confidence", node_evaluate_confidence)
graph_builder.add_node("web_search", node_web_search)
graph_builder.add_node("generate_answer", node_generate_answer)

graph_builder.set_entry_point("vector_search")
graph_builder.add_edge("vector_search", "evaluate_confidence")

graph_builder.add_conditional_edges(
    "evaluate_confidence",      
    route_after_evaluation,     
    {
        "web_search": "web_search",          
        "generate_answer": "generate_answer" 
    }
)

graph_builder.add_edge("web_search", "generate_answer")
graph_builder.add_edge("generate_answer", END)

orchestration_pipeline = graph_builder.compile()
