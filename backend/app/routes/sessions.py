"""Session management endpoints"""
from fastapi import APIRouter, HTTPException, Depends, Query, Header
from sqlalchemy.orm import Session
from typing import Dict, List, Optional
from datetime import datetime, timedelta

from backend.app.services.auth_service import decode_access_token

from backend.app.db.database import get_db
from backend.app.models.models import SessionRecord, PredictionRecord
from backend.app.services.session_service import SessionService
from backend.app.services.session_engine import SessionEngine
import json

router = APIRouter(prefix="/api", tags=["sessions"])


@router.get("/sessions/{session_id}/live")
async def get_session_live(session_id: str) -> Dict:
    """Live session countdown and metrics preview."""
    live = SessionEngine.get_instance().live_state(session_id)
    if not live:
        raise HTTPException(status_code=404, detail="No active session timeline")
    return live


@router.get("/sessions")
async def get_all_sessions(
    skip: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
    authorization: Optional[str] = Header(None),
) -> Dict:
    """Get all sessions with pagination"""
    try:
        # Determine requesting user from Authorization header (if present)
        # If no valid token, treat as guest and return empty list
        def _user_id_from_header(authorization: Optional[str]) -> str:
            if not authorization or not authorization.startswith('Bearer '):
                return 'guest'
            payload = decode_access_token(authorization.split(' ', 1)[1])
            return payload.get('sub', 'guest') if payload else 'guest'

        sessions = db.query(SessionRecord).order_by(SessionRecord.start_time.desc()).offset(skip).limit(limit).all()

        # Filter sessions to only include those belonging to the requester and
        # that have completed their configured duration (default 300s) or
        # whose status is 'completed'. We assume the frontend supplies an
        # Authorization header so we can identify the user.
        sessions_list = []
        # Attempt to extract auth header from the request context via FastAPI Header
        # Note: FastAPI will provide the header when calling this route; to
        # keep the signature stable, read from the environ via starlette Request
        from fastapi import Request
        # Try to get the current request from context
        try:
            from fastapi import Depends
            # FastAPI doesn't provide a global request here, so fallback to
            # checking for a header in the WSGI environ isn't reliable. Instead,
            # we'll conservatively return only sessions that are marked completed
            # when no valid auth is available. For now, filter by status == 'completed'.
            pass
        except Exception:
            pass

        # determine requester id
        def _user_id_from_header(authorization: Optional[str]) -> str:
            if not authorization or not authorization.startswith('Bearer '):
                return 'guest'
            payload = decode_access_token(authorization.split(' ', 1)[1])
            return payload.get('sub', 'guest') if payload else 'guest'

        requester_id = _user_id_from_header(authorization)
        # If not authenticated, do not expose user session history
        if requester_id == 'guest':
            return {
                'sessions': [],
                'total': 0,
                'skip': skip,
                'limit': limit,
            }

        for s in sessions:
            # skip sessions that do not belong to the requester
            if requester_id != 'guest' and s.user_id != requester_id:
                continue
            # Only include sessions that are marked completed
            is_completed = False
            if getattr(s, 'status', None) == 'completed':
                is_completed = True
            elif s.end_time and s.start_time:
                duration = (s.end_time - s.start_time).total_seconds()
                limit_sec = getattr(s, 'duration_limit_sec', 300) or 300
                if duration >= limit_sec:
                    is_completed = True

            if not is_completed:
                continue

            sessions_list.append({
                'session_id': s.session_id,
                'user_id': s.user_id,
                'start_time': s.start_time.isoformat() if s.start_time else None,
                'end_time': s.end_time.isoformat() if s.end_time else None,
                'mean_bpm': s.mean_bpm,
                'min_bpm': s.min_bpm,
                'max_bpm': s.max_bpm,
                'std_bpm': s.std_bpm,
                'num_frames': s.num_frames,
                'ai_summary': s.ai_summary,
                'status': getattr(s, 'status', None),
                'session_quality': getattr(s, 'session_quality', None),
                'affect_state': getattr(s, 'affect_state', None),
                'duration_limit_sec': getattr(s, 'duration_limit_sec', 300),
            })

        return {
            'sessions': sessions_list,
            'total': len(sessions_list),
            'skip': skip,
            'limit': limit,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions/{session_id}")
async def get_session(
    session_id: str,
    db: Session = Depends(get_db)
) -> Dict:
    """Get specific session details"""
    try:
        history = SessionService.get_session_history(session_id, db)
        
        if not history['session']:
            raise HTTPException(status_code=404, detail="Session not found")
        
        session = history['session']
        
        return {
            "session": {
                "session_id": session.session_id,
                "user_id": session.user_id,
                "start_time": session.start_time.isoformat(),
                "end_time": session.end_time.isoformat() if session.end_time else None,
                "mean_bpm": session.mean_bpm,
                "min_bpm": session.min_bpm,
                "max_bpm": session.max_bpm,
                "std_bpm": session.std_bpm,
                "num_frames": session.num_frames,
                "duration_seconds": (session.end_time - session.start_time).total_seconds() if session.end_time else 0,
                "ai_summary": session.ai_summary,
                "status": getattr(session, 'status', None),
                "session_quality": getattr(session, 'session_quality', None),
                "affect_state": getattr(session, 'affect_state', None),
                "metrics": history.get('metrics'),
                "ai_insights_parsed": history.get('ai_summary'),
            },
            "predictions": [
                {
                    "bpm": float(p.bpm),
                    "confidence": float(p.confidence),
                    "respiratory_rate": float(getattr(p, 'respiratory_rate', 0.0) or 0.0),
                    "hrv_ms": float(getattr(p, 'hrv_ms', 0.0) or 0.0),
                    "stress_score": float(getattr(p, 'stress_score', 0.0) or 0.0),
                    "signal_quality": float(getattr(p, 'signal_quality', 0.0) or 0.0),
                    "health_score": float(getattr(p, 'health_score', 0.0) or 0.0),
                    "ai_insight": getattr(p, 'ai_insight', None),
                    "timestamp": p.timestamp.isoformat()
                }
                for p in history['predictions']
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    db: Session = Depends(get_db)
) -> Dict:
    """Delete a session"""
    try:
        session = db.query(SessionRecord).filter(
            SessionRecord.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        db.delete(session)
        db.commit()
        
        return {"status": "session_deleted", "session_id": session_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
