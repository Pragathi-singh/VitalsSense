"""Prediction endpoints"""
from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from sqlalchemy.orm import Session
from typing import Dict, Optional
import numpy as np
import cv2
import os
import time
from pathlib import Path

from backend.app.db.database import get_db
from backend.app.models.models import PredictionRecord
from backend.app.services.inference_service import InferenceService
from backend.app.services.session_service import SessionService
from backend.app.services.session_engine import SessionEngine
from backend.app.services.session_engine import SessionEngine, SESSION_DURATION_SEC
from src.logger import get_logger

logger = get_logger(__name__)

# Track request timing for frequency logging
last_request_time = {}

router = APIRouter(prefix="/api", tags=["predictions"])

inference_service = InferenceService.get_instance()


@router.post("/predict")
async def predict_bpm(
    file: UploadFile = File(...),
    session_id: Optional[str] = None,
    frame_index: int = 0,
    capture_ts_ms: Optional[float] = None,
    db: Session = Depends(get_db)
) -> Dict:
    """
    Predict BPM from uploaded camera frame and optionally store prediction in a session.
    Uses session-level buffering for realistic multi-frame inference.
    """
    if not inference_service.is_ready():
        raise HTTPException(status_code=503, detail="Model not ready")

    try:
        t_receive = time.perf_counter()
        contents = await file.read()
        t_decode_start = time.perf_counter()
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        decode_ms = (time.perf_counter() - t_decode_start) * 1000.0

        now = time.time()
        last_time = last_request_time.get(session_id or 'nosession')
        if last_time is not None:
            interval_ms = int((now - last_time) * 1000)
        else:
            interval_ms = None
        last_request_time[session_id or 'nosession'] = now

        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            logger.error(f"FRAME_INVALID session={session_id} frame_index={frame_index} size={len(contents)} shape={None if frame is None else frame.shape}")
            raise HTTPException(status_code=400, detail="Invalid image")

        if frame_index % 30 == 0:
            h, w, c = frame.shape
            logger.info(
                'FRAME_RECEIVED session=%s frame_index=%s bytes=%s shape=%sx%s interval_ms=%s',
                session_id,
                frame_index,
                len(contents),
                w,
                h,
                interval_ms,
            )

        t_predict_start = time.perf_counter()
        result = inference_service.predict(
            frame,
            session_id=session_id,
            frame_index=frame_index,
            client_ts_ms=capture_ts_ms,
        )
        predict_ms = (time.perf_counter() - t_predict_start) * 1000.0
        serialize_start = time.perf_counter()

        # Validate predictions before persistence
        should_save = _should_persist_prediction(result)
        
        debug_payload = result.get('debug', {}) or {}
        response = {
            "heart_rate": result.get('heart_rate'),
            "respiratory_rate": result.get('respiratory_rate'),
            "respiratory_valid": result.get('respiratory_valid', False),
            "hrv_ms": result.get('hrv_ms'),
            "hrv_valid": result.get('hrv_valid', False),
            "stress_score": result.get('stress_score'),
            "stress_state": result.get('stress_state'),
            "stress_valid": result.get('stress_valid', False),
            "perfusion_score": result.get('perfusion_score'),
            "perfusion_valid": result.get('perfusion_valid', False),
            "signal_quality": result.get('signal_quality'),
            "health_score": result.get('health_score'),
            "confidence": result.get('confidence'),
            "ai_insight": result.get('ai_insight'),
            "status": "success",
            "buffer_fill": result.get('buffer_fill', 0.0),
            "valid_prediction": result.get('valid_prediction', False),
            "face_detected": bool(result.get('face_detected', debug_payload.get('face_detected', False))),
            "roi_valid": bool(debug_payload.get('roi_valid', False)),
            "debug": debug_payload,
        }

        if session_id:
            session_meta = SessionEngine.get_instance().record_frame(
                session_id,
                {**response, 'capture_ts_ms': capture_ts_ms},
            )
            if session_meta:
                response['session_meta'] = session_meta

        if session_id:
            session_meta = SessionEngine.get_instance().record_frame(session_id, response)
            if session_meta:
                response['session_meta'] = session_meta

        # Only persist valid predictions
        if session_id and should_save:
            SessionService.add_prediction(
                session_id=session_id,
                frame_index=frame_index,
                bpm=float(response.get('heart_rate') or 0.0),
                confidence=float(response.get('confidence') or 0.0),
                respiratory_rate=float(response.get('respiratory_rate') or 0.0),
                hrv_ms=float(response.get('hrv_ms') or 0.0),
                stress_score=float(response.get('stress_score') or 0.0),
                signal_quality=float(response.get('signal_quality') or 0.0),
                health_score=float(response.get('health_score') or 0.0),
                ai_insight=response.get('ai_insight'),
                face_detected=bool(result.get('face_detected')),
                db=db,
            )

        serialize_ms = (time.perf_counter() - serialize_start) * 1000.0
        total_ms = (time.perf_counter() - t_receive) * 1000.0
        if frame_index % 15 == 0:
            logger.info(
                'API_TIMING session=%s frame=%s decode_ms=%.1f predict_ms=%.1f serialize_ms=%.1f total_ms=%.1f bytes=%s',
                session_id,
                frame_index,
                decode_ms,
                predict_ms,
                serialize_ms,
                total_ms,
                len(contents),
            )
        return response
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _should_persist_prediction(result: Dict) -> bool:
    """Determine if a prediction should be saved to database"""
    # Reject predictions without valid BPM
    if result.get('heart_rate') is None:
        return False
    
    bpm = result.get('heart_rate', 0.0)
    quality = result.get('signal_quality', 0.0)
    confidence = result.get('confidence', 0.0)
    
    # Reject physiologically invalid BPMs
    if bpm < 30.0 or bpm > 220.0:
        return False
    
    # Require minimum signal quality
    if quality < 0.2:
        return False
    
    # Require minimum confidence
    if confidence < 0.3:
        return False
    
    return True


@router.post("/start-session")
async def start_session(user_id: str, db: Session = Depends(get_db)) -> Dict:
    """Start new 5-minute monitoring session"""
    from backend.app.services.session_engine import SESSION_DURATION_SEC
    session_id = SessionService.create_session(user_id, db)
    return {
        "session_id": session_id,
        "status": "session_started",
        "duration_seconds": SESSION_DURATION_SEC,
        "duration_limit_sec": SESSION_DURATION_SEC,
    }


@router.post("/end-session")
async def end_session(
    session_id: str,
    db: Session = Depends(get_db)
) -> Dict:
    """End monitoring session"""
    try:
        predictions = db.query(PredictionRecord).filter(
            PredictionRecord.session_id == session_id
        ).all()
        bpms = [float(pred.bpm) for pred in predictions if pred.bpm is not None]
        finalized = SessionService.end_session(session_id, bpms, db)
        return {"status": "session_ended", **finalized}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history/{session_id}")
async def get_session_history(
    session_id: str,
    db: Session = Depends(get_db)
) -> Dict:
    """Get session history"""
    try:
        history = SessionService.get_session_history(session_id, db)
        
        if not history['session']:
            raise HTTPException(status_code=404, detail="Session not found")
        
        return {
            "session": {
                "mean_bpm": history['session'].mean_bpm,
                "min_bpm": history['session'].min_bpm,
                "max_bpm": history['session'].max_bpm,
                "std_bpm": history['session'].std_bpm,
                "num_frames": history['session'].num_frames,
                "start_time": history['session'].start_time.isoformat(),
                "end_time": history['session'].end_time.isoformat() if history['session'].end_time else None
            },
            "num_predictions": len(history['predictions'])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
