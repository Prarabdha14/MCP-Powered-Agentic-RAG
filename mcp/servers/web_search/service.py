from typing import List
from api.schemas import SourceAttribution, SourceType
from loguru import logger
from duckduckgo_search import DDGS

class WebSearchService:
    """
    Simulates an MCP Server that provides a web search tool.
    In a true microservice MCP system, this might run on a different port.
    Here, it's a modular Python class.
    """
    
    def __init__(self, max_results: int = 3):
        self.max_results = max_results

    def search(self, query: str) -> List[SourceAttribution]:
        """Executes a search and formats the output into our standard Source schema."""
        logger.info(f"Executing Web Search tool for query: '{query}'")
        
        results = []
        try:
            with DDGS() as ddgs:
                ddg_results = list(ddgs.text(query, max_results=self.max_results))
                
                for r in ddg_results:
                    source = SourceAttribution(
                        url_or_doc_id=r.get("href", "Unknown URL"),
                        snippet=r.get("body", "No snippet available"),
                        source_type=SourceType.WEB
                    )
                    results.append(source)
                    
        except Exception as e:
            logger.error(f"Web search failed: {e}")
            
        return results
