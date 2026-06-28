"""Professional PDF session reports via ReportLab."""
from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any, Dict, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


class ReportService:
    """Generate hospital-style PDF reports from real session data."""

    @staticmethod
    def generate_session_pdf(
        *,
        session: Any,
        metrics: Optional[Dict] = None,
        ai_summary: Optional[Dict] = None,
        patient: Optional[Dict] = None,
    ) -> bytes:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=18, textColor=colors.HexColor('#0f766e'))
        body = []

        body.append(Paragraph(
            '<font color="#0f766e" size="16"><b>VitalSense</b></font> '
            '<font color="#64748b" size="10"> AI Physiological Monitoring</font>',
            styles['Normal'],
        ))
        body.append(Spacer(1, 4))
        body.append(Paragraph('Clinical Wellness Session Report', title_style))
        body.append(Spacer(1, 12))

        patient = patient or {}
        pid = patient.get('name') or 'Patient'
        body.append(Paragraph(f'<b>Patient:</b> {pid}', styles['Normal']))
        if patient.get('age'):
            body.append(Paragraph(
                f'<b>Demographics:</b> Age {patient.get("age")}, {patient.get("gender", "—")}',
                styles['Normal'],
            ))
        if session:
            start = getattr(session, 'start_time', None)
            end = getattr(session, 'end_time', None)
            sid = getattr(session, 'session_id', '—')
            body.append(Paragraph(f'<b>Session ID:</b> {sid[:16]}…', styles['Normal']))
            if start:
                body.append(Paragraph(f'<b>Started:</b> {start.isoformat()} UTC', styles['Normal']))
            if end:
                body.append(Paragraph(f'<b>Ended:</b> {end.isoformat()} UTC', styles['Normal']))
        body.append(Spacer(1, 16))

        metrics = metrics or {}
        bpm_stats = metrics.get('bpm') or {}
        vitals_data = [
            ['Metric', 'Mean', 'Min', 'Max', 'Std'],
            ['Heart Rate (BPM)', _fmt(bpm_stats.get('mean')), _fmt(bpm_stats.get('min')),
             _fmt(bpm_stats.get('max')), _fmt(bpm_stats.get('std'))],
            ['Respiratory Rate', _fmt((metrics.get('respiratory_rate') or {}).get('mean')), '—', '—', '—'],
            ['HRV (ms)', _fmt((metrics.get('hrv_ms') or {}).get('mean')), '—', '—', '—'],
            ['Signal Quality', _fmt((metrics.get('signal_quality') or {}).get('mean')), '—', '—', '—'],
            ['Session Quality', _fmt(metrics.get('session_quality')), '—', '—', '—'],
            ['FFT Consistency', _fmt(metrics.get('fft_consistency')), '—', '—', '—'],
        ]
        tbl = Table(vitals_data, colWidths=[1.6 * inch, 0.9 * inch, 0.7 * inch, 0.7 * inch, 0.7 * inch])
        tbl.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f766e')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0fdfa')]),
        ]))
        body.append(Paragraph('<b>Vitals Summary</b>', styles['Heading2']))
        body.append(tbl)
        body.append(Spacer(1, 14))

        affect = (metrics.get('affect') or {}).get('affect_state') or getattr(session, 'affect_state', None)
        if affect:
            body.append(Paragraph(f'<b>Affect / Wellness State:</b> {affect}', styles['Normal']))
            body.append(Spacer(1, 10))

        ai_summary = ai_summary or {}
        if isinstance(ai_summary, str):
            try:
                ai_summary = json.loads(ai_summary)
            except Exception:
                ai_summary = {'session_summary': ai_summary}

        body.append(Paragraph('<b>AI Physiological Interpretation</b>', styles['Heading2']))
        summary = ai_summary.get('session_summary') or ai_summary.get('gemini_summary') or ''
        if summary:
            body.append(Paragraph(summary, styles['Normal']))
        for finding in (ai_summary.get('findings') or [])[:6]:
            body.append(Paragraph(f'• {finding}', styles['Normal']))
        for rec in (ai_summary.get('recommendations') or [])[:4]:
            body.append(Paragraph(f'→ {rec}', styles['Normal']))
        for warn in (ai_summary.get('warnings') or [])[:3]:
            body.append(Paragraph(f'<font color="red">⚠ {warn}</font>', styles['Normal']))
        body.append(Spacer(1, 20))

        body.append(Paragraph(
            '<i>Disclaimer: This report is generated from camera-based rPPG signals for wellness '
            'monitoring only. It is not a medical diagnosis. Consult a qualified clinician for '
            'clinical decisions.</i>',
            styles['Italic'],
        ))
        body.append(Paragraph(f'Generated {datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")}', styles['Normal']))

        doc.build(body)
        buffer.seek(0)
        return buffer.read()


def _fmt(val) -> str:
    if val is None:
        return '—'
    try:
        return f'{float(val):.1f}'
    except (TypeError, ValueError):
        return str(val)
