"""Run FastAPI backend server"""
import uvicorn
import sys
import os
from src.logger import get_logger

logger = get_logger(__name__)


def main():
    """Run API server"""
    logger.info("=" * 80)
    logger.info("Starting rPPG API Server")
    logger.info("=" * 80)
    
    port = int(os.getenv("PORT", "8001"))
    host = os.getenv("HOST", "0.0.0.0")
    
    logger.info(f"Server configuration: host={host}, port={port}")
    
    uvicorn.run(
        "backend.app.main:app",
        host=host,
        port=port,
        reload=False,
        log_level="info"
    )


if __name__ == '__main__':
    main()
