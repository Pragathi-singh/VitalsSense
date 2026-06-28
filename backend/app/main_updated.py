"""Main FastAPI application"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from backend.app.db.database import init_db
from backend.app.services.inference_service import InferenceService
from backend.app.routes import predictions, health, sessions, analytics, diagnostics, insights, auth

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager"""
    # Startup
    logger.info("Starting rPPG API server...")
    init_db()
    
    # Load model
    try:
        inference_service = InferenceService.get_instance()
        # Use keras model
        inference_service.load_model("models/best_model.keras")
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.warning(f"Model loading failed: {e}. System will operate in predict-only mode.")
    
    yield
    
    # Shutdown
    logger.info("Shutting down rPPG API server...")


# Create FastAPI app
app = FastAPI(
    title="rPPG Healthcare AI System",
    description="Remote Photoplethysmography Heart Rate Monitoring",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router)
app.include_router(predictions.router)
app.include_router(health.router)
app.include_router(sessions.router)
app.include_router(analytics.router)
app.include_router(diagnostics.router)
app.include_router(insights.router)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "rPPG AI Healthcare System API",
        "docs": "/docs",
        "version": "1.0.0"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
