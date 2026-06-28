"""Healthcare assistant — Gemini interpretation + rule fallback on real data."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from backend.app.services.gemini_service import GeminiService


class ChatbotService:
    @staticmethod
    def _latest_session_metrics(current_session: Optional[Dict] = None, session_history: Optional[List[Dict]] = None) -> Dict:
        metrics = (current_session or {}).get('metrics') or (current_session or {}).get('metrics_preview') or {}
        if metrics:
            return metrics

        if session_history:
            for session in session_history:
                mean_bpm = session.get('mean_bpm')
                if mean_bpm is None:
                    continue
                return {
                    'bpm': {
                        'mean': float(mean_bpm),
                        'min': float(session.get('min_bpm') or mean_bpm),
                        'max': float(session.get('max_bpm') or mean_bpm),
                    },
                    'session_quality': float(session.get('session_quality') or 0.0),
                    'affect_state': session.get('affect_state'),
                }

        return {}

    @staticmethod
    def answer(
        question: str,
        *,
        user_id: str = 'guest',
        current_session: Optional[Dict] = None,
        session_history: Optional[List[Dict]] = None,
        patient_profile: Optional[Dict] = None,
        ai_insights: Optional[Dict] = None,
    ) -> Dict[str, str]:
        metrics = ChatbotService._latest_session_metrics(current_session, session_history)
        if GeminiService.is_configured():
            gemini_answer = GeminiService.chat_answer(
                question,
                metrics=metrics,
                profile=patient_profile,
                session_history=session_history,
                insights=ai_insights,
            )
            if gemini_answer:
                return {'answer': gemini_answer, 'sources': ['gemini', 'session_metrics'], 'engine': 'gemini'}

        return {**ChatbotService._rule_answer(
            question,
            current_session=current_session,
            session_history=session_history,
            patient_profile=patient_profile,
            ai_insights=ai_insights,
        ), 'engine': 'rules'}

    @staticmethod
    def _rule_answer(
        question: str,
        *,
        current_session: Optional[Dict] = None,
        session_history: Optional[List[Dict]] = None,
        patient_profile: Optional[Dict] = None,
        ai_insights: Optional[Dict] = None,
    ) -> Dict[str, str]:
        q = (question or '').strip().lower()
        ctx = current_session or {}
        metrics = ChatbotService._latest_session_metrics(current_session, session_history)
        insights = ai_insights or {}

        if not q:
            return {
                'answer': 'Ask me about heart rate, signal quality, recovery, stress, or compare this session with another one.',
                'sources': [],
            }

        if (
            re.search(r'\b(?:hi|hello|hey)\b', q)
            or any(phrase in q for phrase in ['good morning', 'good afternoon', 'good evening'])
        ):
            return {
                'answer': 'Hello. I can help explain your latest session, compare sessions, or summarize heart rate, signal quality, and recovery in plain language.',
                'sources': [],
            }

        if 'compare' in q and session_history and len(session_history) >= 2:
            a, b = session_history[0], session_history[1]
            return {
                'answer': (
                    f'The latest session averaged {a.get("mean_bpm", "—")} BPM, while the previous session averaged {b.get("mean_bpm", "—")} BPM. '
                    'That suggests the rate is broadly stable. Use Analytics to review the full trend over time.'
                ),
                'sources': ['history'],
            }

        bpm = metrics.get('bpm') or {}
        mean_bpm = bpm.get('mean')
        min_bpm = bpm.get('min')
        max_bpm = bpm.get('max')
        quality = metrics.get('session_quality') or metrics.get('quality') or metrics.get('signal_quality')

        if any(token in q for token in ['what is wrong', "what's wrong", 'why was my confidence low', 'why is my confidence low', 'confidence', 'signal quality', 'quality', 'why was it low']):
            quality_text = ''
            if quality is not None:
                quality_pct = round(float(quality) * 100) if float(quality) <= 1 else round(float(quality))
                if quality_pct >= 80:
                    quality_text = f'Your signal quality was about {quality_pct}%, so nothing looks seriously wrong. '
                elif quality_pct >= 60:
                    quality_text = f'Your signal quality was about {quality_pct}%, which is usable but not perfect. '
                else:
                    quality_text = f'Your signal quality was about {quality_pct}%, which is fairly low. '

            return {
                'answer': (
                    f'{quality_text}'
                    'That usually means the camera signal was affected by things like movement, lighting, face position, or brief occlusion. '
                    'Your heart rate alone does not show an emergency here. If you want, I can explain the confidence reading or compare it with another session.'
                ).strip(),
                'sources': ['quality'],
            }

        if any(token in q for token in ['explain latest session', 'explain the latest session', 'latest session', 'session summary', 'summary of this session', 'what happened in this session', 'how was the session']):
            quality_text = ''
            if quality is not None:
                quality_pct = round(float(quality) * 100) if float(quality) <= 1 else round(float(quality))
                quality_text = f' Signal quality was about {quality_pct}%.'

            if mean_bpm is not None:
                range_text = f'{min_bpm:.0f}-{max_bpm:.0f}' if min_bpm is not None and max_bpm is not None else f'{mean_bpm:.0f}'
                severity = 'stable'
                if mean_bpm >= 100 or (max_bpm is not None and max_bpm >= 110):
                    severity = 'elevated'
                elif mean_bpm < 50:
                    severity = 'lower than usual'

                return {
                    'answer': (
                        f'Your latest session looks {severity}. The average heart rate was {mean_bpm:.0f} BPM with a range of {range_text}.{quality_text} '
                        'Nothing here points to an emergency. If you felt unwell, the signal quality or motion may have affected the reading more than the heart rate itself.'
                    ).strip(),
                    'sources': ['bpm', 'quality'],
                }

        if (
            'serious' in q
            or 'serous' in q
            or 'serious?' in q
            or 'danger' in q
            or 'worry' in q
            or 'is it bad' in q
            or 'good bpm' in q
            or 'bad bpm' in q
        ) and mean_bpm is not None:
            severity = 'low risk'
            if mean_bpm >= 100 or (max_bpm is not None and max_bpm >= 110):
                severity = 'elevated'
            elif mean_bpm < 50:
                severity = 'lower than usual'

            quality_text = ''
            if quality is not None:
                quality_pct = round(float(quality) * 100) if float(quality) <= 1 else round(float(quality))
                quality_text = f' Signal quality was about {quality_pct}%.'

            range_text = f'{min_bpm:.0f}-{max_bpm:.0f}' if min_bpm is not None and max_bpm is not None else f'{mean_bpm:.0f}'

            return {
                'answer': (
                    f'This session does not look urgent. The average heart rate was {mean_bpm:.0f} BPM '
                    f'with a range of {range_text}, which is {severity}. '
                    'There is no sign here of an emergency from the available data.'
                    f'{quality_text}'
                ).strip(),
                'sources': ['bpm', 'quality'],
            }

        if mean_bpm is not None:
            quality_text = ''
            if quality is not None:
                quality_pct = round(float(quality) * 100) if float(quality) <= 1 else round(float(quality))
                quality_text = f' Signal quality was about {quality_pct}%.'

            range_text = f'{min_bpm:.0f}-{max_bpm:.0f}' if min_bpm is not None and max_bpm is not None else f'{mean_bpm:.0f}'

            return {
                'answer': (
                    f'The session heart rate averaged {mean_bpm:.0f} BPM, ranging from {range_text}. '
                    'That is within a normal resting range.'
                    f'{quality_text}'
                ),
                'sources': ['bpm'],
            }

        if insights.get('session_summary'):
            summary = insights['session_summary']
            if isinstance(summary, dict):
                summary = summary.get('message') or summary.get('summary') or 'A session summary is available.'
            return {'answer': str(summary), 'sources': ['ai_insights']}

        if mean_bpm is not None:
            quality_text = ''
            if quality is not None:
                quality_pct = round(float(quality) * 100) if float(quality) <= 1 else round(float(quality))
                quality_text = f' Signal quality was about {quality_pct}%.'
            range_text = f'{min_bpm:.0f}-{max_bpm:.0f}' if min_bpm is not None and max_bpm is not None else f'{mean_bpm:.0f}'

            return {
                'answer': (
                    f'Based on your latest completed session, the average heart rate was {mean_bpm:.0f} BPM '
                    f'with a range of {range_text}. That is not an emergency pattern. '
                    'If you want, I can explain what it means for recovery, stress, or compare it with another session.'
                    f'{quality_text}'
                ).strip(),
                'sources': ['history'],
            }

        return {
            'answer': 'I can still help. Ask me about heart rate, signal quality, recovery, stress, or what your numbers usually mean.',
            'sources': [],
        }
