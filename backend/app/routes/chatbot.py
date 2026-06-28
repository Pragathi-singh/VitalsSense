"""AI healthcare assistant with persistence."""
import json
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.models.models import SessionRecord, ChatMessageRecord
from backend.app.services.chatbot_service import ChatbotService
from backend.app.services.session_engine import SessionEngine
from backend.app.services.auth_service import AuthService, decode_access_token

router = APIRouter(prefix='/api', tags=['chatbot'])


class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None


def _user_id(authorization: Optional[str] = Header(None)) -> str:
    if authorization and authorization.startswith('Bearer '):
        payload = decode_access_token(authorization.split(' ', 1)[1])
        if payload:
            return payload.get('sub', 'guest')
    return 'guest'


@router.post('/chatbot/ask')
async def ask_chatbot(
    request: ChatRequest,
    db: Session = Depends(get_db),
    authorization: Optional[str] = Header(None),
) -> Dict:
    user_id = _user_id(authorization)
    current_session = None
    ai_insights = None
    patient_profile = AuthService.get_profile(db, user_id) if user_id != 'guest' else None

    if request.session_id:
        live = SessionEngine.get_instance().live_state(request.session_id)
        if live:
            current_session = live
        rec = db.query(SessionRecord).filter(
            SessionRecord.session_id == request.session_id
        ).first()
        if rec:
            # If full metrics JSON exists, load it. Otherwise build a lightweight preview
            if rec.metrics_json:
                try:
                    metrics = json.loads(rec.metrics_json)
                    current_session = current_session or { 'metrics': metrics }
                    if current_session:
                        current_session['metrics'] = metrics
                except Exception:
                    pass
            else:
                # Construct a minimal metrics preview from session summary fields
                try:
                    preview = {
                        'bpm': {
                            'mean': float(rec.mean_bpm) if rec.mean_bpm is not None else None,
                            'min': float(getattr(rec, 'min_bpm', 0) or 0),
                            'max': float(getattr(rec, 'max_bpm', 0) or 0),
                        },
                        'session_quality': float(getattr(rec, 'session_quality', 0) or 0),
                        'num_frames': int(getattr(rec, 'num_frames', 0) or 0),
                        'start_time': rec.start_time.isoformat() if rec.start_time else None,
                        'end_time': rec.end_time.isoformat() if rec.end_time else None,
                    }
                    current_session = current_session or { 'metrics_preview': preview }
                    if current_session:
                        current_session['metrics_preview'] = preview
                except Exception:
                    pass
            if rec.ai_summary:
                try:
                    ai_insights = json.loads(rec.ai_summary)
                except Exception:
                    ai_insights = {'session_summary': rec.ai_summary}

    sessions = db.query(SessionRecord).order_by(SessionRecord.start_time.desc()).limit(10).all()
    session_history = [
        {
            'session_id': s.session_id,
            'mean_bpm': s.mean_bpm,
            'session_quality': s.session_quality,
            'affect_state': s.affect_state,
            'start_time': s.start_time.isoformat() if s.start_time else None,
        }
        for s in sessions
    ]

    db.add(ChatMessageRecord(
        user_id=user_id,
        session_id=request.session_id,
        role='user',
        content=request.question[:2000],
    ))
    db.commit()

    result = ChatbotService.answer(
        request.question,
        user_id=user_id,
        current_session=current_session,
        session_history=session_history,
        patient_profile=patient_profile,
        ai_insights=ai_insights,
    )

    db.add(ChatMessageRecord(
        user_id=user_id,
        session_id=request.session_id,
        role='assistant',
        content=result.get('answer', '')[:8000],
    ))
    db.commit()

    return result


@router.get('/chatbot/history')
async def chat_history(
    limit: int = 50,
    db: Session = Depends(get_db),
    authorization: Optional[str] = Header(None),
) -> Dict:
    user_id = _user_id(authorization)
    rows = (
        db.query(ChatMessageRecord)
        .filter(ChatMessageRecord.user_id == user_id)
        .order_by(ChatMessageRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    messages = [
        {
            'role': r.role,
            'content': r.content,
            'session_id': r.session_id,
            'created_at': r.created_at.isoformat() if r.created_at else None,
        }
        for r in reversed(rows)
    ]
    return {'messages': messages}
