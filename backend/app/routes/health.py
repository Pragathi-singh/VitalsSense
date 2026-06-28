"""Health check endpoints"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from typing import Dict

from backend.app.db.database import get_db
from backend.app.services.inference_service import InferenceService
from datetime import datetime

router = APIRouter(prefix="/api", tags=["health"])

inference_service = InferenceService.get_instance()


@router.get("/health")
async def health_check(db: Session = Depends(get_db)) -> Dict:
    """Health check endpoint"""
    model_ready = inference_service.is_ready()
    model_backend = None
    try:
        if inference_service.inference_engine is not None:
            model_backend = inference_service.inference_engine.model_backend
    except Exception:
        model_backend = None

    return {
        "status": "healthy" if model_ready else "degraded",
        "model_loaded": model_ready,
        "model_backend": model_backend,
        "timestamp": datetime.utcnow().isoformat() + 'Z'
    }


@router.get("/info")
async def get_info() -> Dict:
    """Get system information"""
    return {
        "name": "rPPG AI Healthcare System",
        "version": "1.0.0",
        "description": "Remote Photoplethysmography Heart Rate Monitoring",
        "api_version": "1.0"
    }
