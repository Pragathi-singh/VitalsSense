"""AI Health Insights endpoints"""
from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from typing import Dict

from backend.app.db.database import get_db
from backend.app.models.models import PredictionRecord
from backend.app.services.insights_engine import InsightsEngine
from backend.app.models.models import SessionRecord
from backend.app.db.database import get_db
from sqlalchemy.orm import Session
import json

router = APIRouter(prefix="/api", tags=["insights"])


@router.get("/insights/{session_id}")
async def get_session_insights(
    session_id: str,
    db: Session = Depends(get_db)
) -> Dict:
    """Get AI-generated health insights for a session"""
    try:
        predictions = db.query(PredictionRecord).filter(
            PredictionRecord.session_id == session_id
        ).order_by(PredictionRecord.timestamp).all()
        
        if not predictions:
            raise HTTPException(status_code=404, detail="No predictions found for session")
        
        bpms = [float(p.bpm) for p in predictions]
        confidences = [float(p.confidence) for p in predictions]
        
        # Calculate session duration
        if len(predictions) > 1:
            duration = (predictions[-1].timestamp - predictions[0].timestamp).total_seconds()
        else:
            duration = 0
        
        # Generate insights
        insights_result = InsightsEngine.analyze_session(bpms, confidences, duration)
        
        return {
            "session_id": session_id,
            "analysis": insights_result
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/insights/analyze")
async def analyze_bpm_data(
    bpm_data: Dict
) -> Dict:
    """Analyze arbitrary BPM data and generate insights"""
    try:
        bpms = bpm_data.get("bpms", [])
        confidences = bpm_data.get("confidences", [1.0] * len(bpms))
        duration = bpm_data.get("duration_seconds", 0)
        
        if not bpms:
            raise HTTPException(status_code=400, detail="No BPM data provided")
        
        # Ensure lengths match
        if len(confidences) != len(bpms):
            confidences = [1.0] * len(bpms)
        
        insights_result = InsightsEngine.analyze_session(bpms, confidences, duration)
        
        return insights_result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post('/insights/generate')
async def generate_and_store_insight(session_id: str, db: Session = Depends(get_db)) -> Dict:
    """Generate AI insights for a session and persist summary into SessionRecord.ai_summary"""
    try:
        preds = db.query(PredictionRecord).filter(PredictionRecord.session_id == session_id).order_by(PredictionRecord.timestamp).all()
        if not preds:
            raise HTTPException(status_code=404, detail='No predictions for session')

        # Filter for valid predictions (non-zero BPM, acceptable quality)
        valid_preds = [
            p for p in preds 
            if p.bpm is not None and p.bpm > 30.0 and p.bpm < 220.0 
            and float(p.signal_quality or 0.0) > 0.2
            and float(p.confidence or 0.0) > 0.3
        ]
        
        # Check if we have any valid predictions
        if not valid_preds:
            # Return insufficient signal message instead of generating from invalid data
            insufficient_analysis = {
                "status": "insufficient_signal",
                "message": "Insufficient physiological signal for reliable analysis. Please ensure face is clearly visible and camera is stable.",
                "metrics": {
                    "mean_bpm": 0.0,
                    "num_valid_predictions": 0,
                    "duration_seconds": 0
                },
                "insights": [],
                "recommendations": [
                    {
                        "title": "Improve Signal Quality",
                        "category": "technical",
                        "priority": "high",
                        "action": "Ensure face is clearly visible, stable lighting, and camera is steady."
                    }
                ],
                "gemini_summary": None
            }
            
            # Persist insufficient signal status
            session = db.query(SessionRecord).filter(SessionRecord.session_id == session_id).first()
            if session:
                session.ai_summary = json.dumps(insufficient_analysis)
                db.commit()
            
            return { 'session_id': session_id, 'analysis': insufficient_analysis }
        
        # Generate insights only from valid predictions
        bpms = [float(p.bpm) for p in valid_preds]
        confidences = [float(p.confidence) for p in valid_preds]
        session = db.query(SessionRecord).filter(SessionRecord.session_id == session_id).first()
        duration = (session.end_time - session.start_time).total_seconds() if session and session.end_time and session.start_time else 0

        analysis = InsightsEngine.analyze_session(bpms, confidences, duration)

        # Persist serialized analysis into session
        if session:
            session.ai_summary = json.dumps(analysis)
            db.commit()

        return { 'session_id': session_id, 'analysis': analysis }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
