from api.router import api_router
from fastapi import FastAPI
from loguru import logger 
import sys

logger.remove()
logger.add(
    sys.stdout, 
    colorize=True, 
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)

def create_app() -> FastAPI:
    logger.info("Initializing RAG")

    app = FastAPI(
        title="MCP RAG", 
        version="1.0.0"
    )
    
    app.include_router(api_router, prefix="/api/v1")

    @app.on_event("startup")
    async def startup_event():
        logger.success("Application started successfully")

    @app.get("/health")
    async def health_check():
        logger.debug("Health check hit via swagger")
        return {"status": "healthy", "message": "FastAPI is running with Logguru!"}
    
    return app


app = create_app()
