import wikipedia
from mcp.server.fastmcp import FastMCP
from typing import List
from api.schemas import SourceAttribution, SourceType
from loguru import logger
import sys

logger.remove()
logger.add(sys.stderr, level="INFO")

mcp = FastMCP("WikipediaSearchServer")

@mcp.tool()
def web_search(query: str, max_results: int = 3) -> List[dict]:
    """
    Searches Wikipedia for the given query and returns snippets and links.
    Extracts a clean search keyword from the query for better Wikipedia results.
    """
    # Strip conversational filler to get a cleaner Wikipedia search term
    stopwords = [
        "whats", "what's", "what", "is", "the", "latest", "launched", "by",
        "in", "tell", "me", "about", "please", "can", "you", "find", "search",
        "for", "give", "information", "on", "new", "recently", "a", "an"
    ]
    tokens = query.lower().split()
    keywords = [t for t in tokens if t not in stopwords]
    clean_query = " ".join(keywords) if keywords else query
    
    logger.info(f"MCP SERVER: Searching Wikipedia for: '{clean_query}' (original: '{query}')")
    
    results = []
    try:
        search_results = wikipedia.search(clean_query, results=max_results)
        
        for title in search_results:
            try:
                page = wikipedia.page(title, auto_suggest=False)
                source = SourceAttribution(
                    url_or_doc_id=page.url,
                    snippet=page.summary[:500] + "...",
                    source_type=SourceType.WEB
                )
                results.append(source)
            except Exception as page_err:
                logger.warning(f"Could not retrieve page '{title}': {page_err}")
                continue
                
    except Exception as e:
        logger.error(f"Wikipedia search failed: {e}")
        
    return [r.model_dump() for r in results]

if __name__ == "__main__":
    mcp.run(transport="stdio")
