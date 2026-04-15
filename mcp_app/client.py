import asyncio
from typing import List, Optional
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from config import config
from api.schemas import SourceAttribution
from loguru import logger

class McpClientManager:
    """
    The central manager that connects to various MCP tool servers.
    """
    
    def __init__(self):
        import os
        env = os.environ.copy()
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = project_root

        self.web_search_params = StdioServerParameters(
            command="python",
            args=[config.web_search_server_path],
            env=env 
        )
        self.vector_search_params = StdioServerParameters(
            command="python",
            args=[config.vector_search_server_path],
            env=env 
        )





    async def call_tool(self, server_type: str, tool_name: str, arguments: dict) -> List[SourceAttribution]:
        """
        Connects to a server, calls a tool, and parses the JSON result.
        FastMCP returns each list item as a separate TextContent block,
        so we iterate over all content blocks and parse each one.
        """
        import json
        params = self.web_search_params if server_type == "web" else self.vector_search_params
        
        logger.info(f"MCP CLIENT: Connecting to {server_type} server to call {tool_name}...")
        
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                
                result = await session.call_tool(tool_name, arguments)
                
                if not result.content:
                    logger.warning(f"MCP CLIENT: No content returned from {server_type}")
                    return []
                
                results = []
                
                # Iterate over ALL content blocks (FastMCP creates one per list item)
                for content_block in result.content:
                    raw_text = getattr(content_block, "text", None)
                    if not raw_text:
                        continue
                    
                    try:
                        data = json.loads(raw_text)
                    except json.JSONDecodeError:
                        logger.warning(f"MCP CLIENT: Skipping non-JSON content: {raw_text[:200]}")
                        continue
                    
                    # Handle: single dict (one source)
                    if isinstance(data, dict):
                        results.append(SourceAttribution(**data))
                    # Handle: list of dicts (multiple sources in one block)
                    elif isinstance(data, list):
                        for item in data:
                            if isinstance(item, str):
                                try:
                                    item = json.loads(item)
                                except:
                                    pass
                            if isinstance(item, dict):
                                results.append(SourceAttribution(**item))
                
                logger.info(f"MCP CLIENT: Parsed {len(results)} sources from {server_type}")
                return results


mcp_manager = McpClientManager()
