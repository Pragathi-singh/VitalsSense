"""Session service for managing sessions"""
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
from sqlalchemy.orm import Session

from backend.app.models.models import SessionRecord, PredictionRecord
from backend.app.services.insights_engine import InsightsEngine
from backend.app.services.session_engine import SessionEngine, SESSION_DURATION_SEC
from backend.app.services.affect_engine import infer_affect_state


class SessionService:
    """Manage user sessions"""

    @staticmethod
    def create_session(user_id: str, db: Session) -> str:
        """Create new 5-minute monitoring session."""
        session_id = str(uuid.uuid4())
        session = SessionRecord(
            session_id=session_id,
            user_id=user_id,
            start_time=datetime.utcnow(),
            mean_bpm=0,
            min_bpm=0,
            max_bpm=0,
            std_bpm=0,
            num_frames=0,
            status='active',
            duration_limit_sec=SESSION_DURATION_SEC,
        )
        db.add(session)
        db.commit()
        SessionEngine.get_instance().register(session_id, user_id)
        return session_id

    @staticmethod
    def end_session(session_id: str, bpms: List[float], db: Session) -> Dict:
        """End session, finalize metrics, AI insights, and affect state."""
        session = db.query(SessionRecord).filter(
            SessionRecord.session_id == session_id
        ).first()

        engine = SessionEngine.get_instance()
        timeline_metrics = engine.finalize(session_id) or {}

        preds = db.query(PredictionRecord).filter(
            PredictionRecord.session_id == session_id
        ).all()
        bpms_local = [float(p.bpm) for p in preds if p.bpm is not None]
        confs = [float(p.confidence) for p in preds]
        signal_quality_vals = [float(p.signal_quality) for p in preds if p.signal_quality is not None]
        rr_vals = [float(p.respiratory_rate) for p in preds if p.respiratory_rate]
        hrv_vals = [float(p.hrv_ms) for p in preds if p.hrv_ms]

        if session:
            session.end_time = datetime.utcnow()
            session.status = 'completed'
            use_bpms = bpms_local if bpms_local else bpms
            if use_bpms:
                session.mean_bpm = float(np.mean(use_bpms))
                session.min_bpm = float(np.min(use_bpms))
                session.max_bpm = float(np.max(use_bpms))
                session.std_bpm = float(np.std(use_bpms))
            session.num_frames = len(preds) or timeline_metrics.get('frame_count', 0)

            duration = 0.0
            if session.end_time and session.start_time:
                duration = (session.end_time - session.start_time).total_seconds()

            if timeline_metrics:
                affect = infer_affect_state(
                    bpm_series=timeline_metrics.get('bpm_series', use_bpms),
                    hrv_series=timeline_metrics.get('hrv_series', hrv_vals),
                    rr_series=timeline_metrics.get('respiratory_series', rr_vals),
                    motion_scores=timeline_metrics.get('motion_series', []),
                    confidence_scores=timeline_metrics.get('confidence_series', confs),
                    stress_states=timeline_metrics.get('stress_states', []),
                    session_quality=float(timeline_metrics.get('session_quality', 0.0)),
                )
                timeline_metrics['affect'] = affect
                session.affect_state = affect.get('affect_state')
                sq = float(timeline_metrics.get('session_quality', 0.0))
            else:
                sq = 0.0

            if sq <= 0.0:
                fallback_conf = float(np.mean(confs)) if confs else 0.0
                fallback_signal = float(np.mean(signal_quality_vals)) if signal_quality_vals else 0.0
                fallback_motion = 0.5
                sq = float(np.clip(0.6 * fallback_conf + 0.4 * fallback_signal + 0.1 * fallback_motion, 0.0, 1.0))

            session.session_quality = sq
            session.wellness_score = round(sq * 100, 1)
            session.session_phase = 'completed'

            try:
                analysis = InsightsEngine.analyze_session_extended(
                    bpms=use_bpms or timeline_metrics.get('bpm_series', []),
                    confidences=confs,
                    duration_seconds=duration,
                    metrics=timeline_metrics,
                )
                session.ai_summary = json.dumps(analysis)
                if timeline_metrics:
                    timeline_metrics['ai_insights'] = analysis
            except Exception:
                session.ai_summary = None

            if timeline_metrics:
                session.metrics_json = json.dumps(timeline_metrics)
            db.commit()

        return {
            'session_id': session_id,
            'status': 'completed',
            'metrics': timeline_metrics,
            'ai_summary': json.loads(session.ai_summary) if session and session.ai_summary else None,
        }

    @staticmethod
    def add_prediction(
        session_id: str,
        frame_index: int,
        bpm: float,
        confidence: float,
        respiratory_rate: float = 0.0,
        hrv_ms: float = 0.0,
        stress_score: float = 0.0,
        signal_quality: float = 0.0,
        health_score: float = 0.0,
        ai_insight: str = None,
        face_detected: bool = False,
        db: Session = None,
    ):
        """Add prediction record"""
        prediction = PredictionRecord(
            session_id=session_id,
            frame_index=frame_index,
            bpm=bpm,
            confidence=confidence,
            respiratory_rate=respiratory_rate,
            hrv_ms=hrv_ms,
            stress_score=stress_score,
            signal_quality=signal_quality,
            health_score=health_score,
            ai_insight=ai_insight,
            face_detected=face_detected,
            timestamp=datetime.utcnow(),
        )
        db.add(prediction)
        db.commit()

    @staticmethod
    def get_session_history(session_id: str, db: Session):
        """Get session history"""
        session = db.query(SessionRecord).filter(
            SessionRecord.session_id == session_id
        ).first()

        predictions = db.query(PredictionRecord).filter(
            PredictionRecord.session_id == session_id
        ).all()

        metrics = None
        if session and session.metrics_json:
            try:
                metrics = json.loads(session.metrics_json)
            except Exception:
                metrics = None

        ai_summary = None
        if session and session.ai_summary:
            try:
                ai_summary = json.loads(session.ai_summary)
            except Exception:
                ai_summary = session.ai_summary

        return {
            'session': session,
            'predictions': predictions,
            'metrics': metrics,
            'ai_summary': ai_summary,
        }
