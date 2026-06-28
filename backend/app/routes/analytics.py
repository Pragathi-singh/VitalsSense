"""Analytics endpoints"""
from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from typing import Dict, List
from datetime import datetime, timedelta
import numpy as np

from backend.app.db.database import get_db
from backend.app.models.models import SessionRecord, PredictionRecord

router = APIRouter(prefix="/api", tags=["analytics"])


@router.get("/analytics/trends")
async def get_bpm_trends(
    session_id: str = Query(..., description="Session ID"),
    db: Session = Depends(get_db)
) -> Dict:
    """Get BPM trends for a session"""
    try:
        predictions = db.query(PredictionRecord).filter(
            PredictionRecord.session_id == session_id
        ).order_by(PredictionRecord.timestamp).all()
        
        if not predictions:
            raise HTTPException(status_code=404, detail="No predictions found")
        
        bpms = [float(p.bpm) for p in predictions]
        timestamps = [p.timestamp.isoformat() for p in predictions]

        respiratory = [float(p.respiratory_rate or 0.0) for p in predictions]
        hrvs = [float(p.hrv_ms or 0.0) for p in predictions]
        stress = [float(p.stress_score or 0.0) for p in predictions]
        quality = [float(p.signal_quality or 0.0) for p in predictions]

        trends = []
        for i, t in enumerate(timestamps):
            trends.append({
                'timestamp': t,
                'time_index': i,
                'bpm': bpms[i],
                'respiratory_rate': respiratory[i],
                'hrv_ms': hrvs[i],
                'stress_score': stress[i],
                'signal_quality': quality[i],
            })

        return {
            'session_id': session_id,
            'trends': trends,
            'statistics': {
                'mean_bpm': float(np.mean(bpms)),
                'min_bpm': float(np.min(bpms)),
                'max_bpm': float(np.max(bpms)),
                'std_bpm': float(np.std(bpms)),
                'median_bpm': float(np.median(bpms)),
                'mean_respiratory_rate': float(np.mean(respiratory)),
                'mean_hrv_ms': float(np.mean(hrvs)),
                'mean_stress': float(np.mean(stress)),
                'mean_signal_quality': float(np.mean(quality)),
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analytics/statistics")
async def get_statistics(
    session_id: str = Query(..., description="Session ID"),
    db: Session = Depends(get_db)
) -> Dict:
    """Get detailed statistics for a session"""
    try:
        session = db.query(SessionRecord).filter(
            SessionRecord.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        predictions = db.query(PredictionRecord).filter(
            PredictionRecord.session_id == session_id
        ).all()
        
        if not predictions:
            return {
                "session_id": session_id,
                "statistics": {
                    "mean_bpm": session.mean_bpm,
                    "min_bpm": session.min_bpm,
                    "max_bpm": session.max_bpm,
                    "std_bpm": session.std_bpm,
                    "num_predictions": len(predictions),
                    "duration_seconds": (session.end_time - session.start_time).total_seconds() if session.end_time else 0
                }
            }
        
        bpms = [float(p.bpm) for p in predictions]
        confidences = [float(p.confidence) for p in predictions]
        
        # Calculate quartiles
        sorted_bpms = sorted(bpms)
        q1_idx = len(sorted_bpms) // 4
        q2_idx = len(sorted_bpms) // 2
        q3_idx = 3 * len(sorted_bpms) // 4
        
        return {
            "session_id": session_id,
            "statistics": {
                "mean_bpm": float(np.mean(bpms)),
                "median_bpm": float(np.median(bpms)),
                "min_bpm": float(np.min(bpms)),
                "max_bpm": float(np.max(bpms)),
                "std_bpm": float(np.std(bpms)),
                "q1_bpm": float(sorted_bpms[q1_idx]),
                "q3_bpm": float(sorted_bpms[q3_idx]),
                "mean_confidence": float(np.mean(confidences)),
                "num_predictions": len(predictions),
                "duration_seconds": (session.end_time - session.start_time).total_seconds() if session.end_time else 0,
                "start_time": session.start_time.isoformat(),
                "end_time": session.end_time.isoformat() if session.end_time else None
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analytics/signal-quality")
async def get_signal_quality(
    session_id: str = Query(..., description="Session ID"),
    db: Session = Depends(get_db)
) -> Dict:
    """Get signal quality metrics for a session"""
    try:
        predictions = db.query(PredictionRecord).filter(
            PredictionRecord.session_id == session_id
        ).all()
        
        if not predictions:
            raise HTTPException(status_code=404, detail="No predictions found")
        
        confidences = [float(p.confidence) for p in predictions]
        face_detected_count = sum(1 for p in predictions if p.face_detected)
        
        quality_ranges = {
            "excellent": sum(1 for c in confidences if c >= 0.9),
            "good": sum(1 for c in confidences if 0.7 <= c < 0.9),
            "fair": sum(1 for c in confidences if 0.5 <= c < 0.7),
            "poor": sum(1 for c in confidences if c < 0.5)
        }
        
        return {
            "session_id": session_id,
            "quality_metrics": {
                "mean_confidence": float(np.mean(confidences)),
                "min_confidence": float(np.min(confidences)),
                "max_confidence": float(np.max(confidences)),
                "face_detection_rate": float(face_detected_count / len(predictions)) if predictions else 0.0
            },
            "quality_distribution": quality_ranges,
            "total_frames": len(predictions)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
