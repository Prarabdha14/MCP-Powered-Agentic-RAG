from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class Settings(BaseSettings):
    """
    Central configuration for the MCP RAG system.
    """
    
    mistral_api_key: str = Field(default="RcV8PCSdIxEhOiJdRvf7tFRuzcRzCv98")
    
    mistral_model: str = "mistral-large-latest"
    
    web_search_server_path: str = os.path.join(BASE_DIR, "mcp_app", "servers", "web_search", "service.py")
    vector_search_server_path: str = os.path.join(BASE_DIR, "mcp_app", "servers", "vector_search", "service.py")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

config = Settings()
