"""PDF report endpoints"""
import json
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.models.models import SessionRecord, PatientProfileRecord
from backend.app.services.report_service import ReportService

router = APIRouter(prefix='/api', tags=['reports'])


@router.get('/reports/{session_id}/pdf')
async def download_session_pdf(session_id: str, db: Session = Depends(get_db)):
    """Download professional PDF report for a completed session."""
    session = db.query(SessionRecord).filter(SessionRecord.session_id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail='Session not found')

    metrics = None
    if session.metrics_json:
        try:
            metrics = json.loads(session.metrics_json)
        except Exception:
            metrics = None

    ai_summary = None
    if session.ai_summary:
        try:
            ai_summary = json.loads(session.ai_summary)
        except Exception:
            ai_summary = {'session_summary': session.ai_summary}

    patient = None
    if session.user_id:
        profile = db.query(PatientProfileRecord).filter(
            PatientProfileRecord.user_id == session.user_id
        ).first()
        if profile:
            patient = {
                'name': profile.name,
                'age': profile.age,
                'gender': profile.gender,
            }

    pdf_bytes = ReportService.generate_session_pdf(
        session=session,
        metrics=metrics,
        ai_summary=ai_summary,
        patient=patient,
    )
    session.report_generated = True
    db.commit()

    return Response(
        content=pdf_bytes,
        media_type='application/pdf',
        headers={'Content-Disposition': f'attachment; filename="vitalsense_report_{session_id[:8]}.pdf"'},
    )
