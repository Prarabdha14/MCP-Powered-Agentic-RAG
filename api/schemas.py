from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class SourceType(str, Enum):
    VECTOR = "vector"
    WEB = "web"

class SourceAttribution(BaseModel):
    """Represents a piece of context retrieved to help answer the user."""

    url_or_doc_id: str = Field(..., description="The URL or Document ID of the source.")
    snippet: str = Field(..., description="The snippet of text retrieved from the source.")
    source_type: SourceType = Field(..., description="The type of source.")

class QueryRequest(BaseModel):
    """The incoming payload from the user interface"""
    query: str = Field(..., description="The user's query.")
    session_id: Optional[str] = Field(None, description="The session ID.")

class QueryResponse(BaseModel):
    """The response payload sent back to the user interface"""
    answer: str = Field(..., description="The answer to the user's query.")
    sources: List[SourceAttribution] = Field(..., description="The sources used to generate the answer.")
    tools_used: List[str] = Field(...,default_factory=list, description="The tools used to generate the answer.")    

