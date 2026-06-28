"""Diagnostics and system status endpoints"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from typing import Dict
import psutil
import time
from datetime import datetime

from backend.app.db.database import get_db
from backend.app.services.inference_service import InferenceService

router = APIRouter(prefix="/api", tags=["diagnostics"])

inference_service = InferenceService.get_instance()
start_time = time.time()


@router.get("/system-status")
async def get_system_status(db: Session = Depends(get_db)) -> Dict:
    """Get comprehensive system status"""
    
    # Get system metrics
    cpu_percent = psutil.cpu_percent(interval=0.1)
    memory_info = psutil.virtual_memory()
    
    # Calculate uptime
    uptime_seconds = time.time() - start_time
    uptime_hours = uptime_seconds / 3600
    
    return {
        "status": "operational",
        "timestamp": datetime.utcnow().isoformat(),
        "backend": {
            "status": "healthy",
            "uptime_seconds": uptime_seconds,
            "uptime_hours": round(uptime_hours, 2)
        },
        "model": {
            "status": "loaded" if inference_service.is_ready() else "not_loaded",
            "ready": inference_service.is_ready()
        },
        "system": {
            "cpu_percent": cpu_percent,
            "memory_percent": memory_info.percent,
            "memory_available_mb": memory_info.available / (1024 * 1024)
        },
        "database": {
            "status": "connected",
            "type": "sqlite"
        }
    }


@router.get("/diagnostics/inference")
async def get_inference_diagnostics() -> Dict:
    """Get inference engine diagnostics"""
    return {
        "model_loaded": inference_service.is_ready(),
        "inference_engine": {
            "status": "ready" if inference_service.is_ready() else "not_ready",
            "ready": inference_service.is_ready()
        },
        "timestamp": datetime.utcnow().isoformat()
    }


@router.get("/diagnostics/database")
async def get_database_diagnostics(db: Session = Depends(get_db)) -> Dict:
    """Get database diagnostics"""
    try:
        # Try simple query to verify connection
        result = db.execute("SELECT 1")
        
        return {
            "status": "connected",
            "database_type": "sqlite",
            "connection_test": "success",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }


@router.get("/diagnostics/all")
async def get_all_diagnostics(db: Session = Depends(get_db)) -> Dict:
    """Get all diagnostics"""
    cpu_percent = psutil.cpu_percent(interval=0.1)
    memory_info = psutil.virtual_memory()
    
    uptime_seconds = time.time() - start_time
    
    return {
        "status": "operational",
        "timestamp": datetime.utcnow().isoformat(),
        "components": {
            "backend": {
                "status": "healthy",
                "uptime_seconds": uptime_seconds
            },
            "model": {
                "status": "loaded" if inference_service.is_ready() else "not_loaded",
                "ready": inference_service.is_ready()
            },
            "database": {
                "status": "connected",
                "type": "sqlite"
            }
        },
        "system_metrics": {
            "cpu_percent": cpu_percent,
            "memory_percent": memory_info.percent,
            "memory_available_mb": round(memory_info.available / (1024 * 1024), 2)
        }
    }
