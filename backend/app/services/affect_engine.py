"""Advanced wellness / affect state from real physiology (no fabricated emotions)."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

AFFECT_LABELS = (
    'Calm',
    'Relaxed',
    'Focused',
    'Elevated',
    'Fatigued',
    'Restless',
    'Recovery State',
    'Insufficient signal',
)


def infer_affect_state(
    *,
    bpm_series: List[float],
    hrv_series: List[float],
    rr_series: List[float],
    motion_scores: List[float],
    confidence_scores: List[float],
    stress_states: List[str],
    session_quality: float = 0.0,
) -> Dict:
    """Infer affect label from temporal physiology only."""
    if len(bpm_series) < 3 or np.mean(confidence_scores or [0]) < 0.25:
        return {
            'affect_state': 'Insufficient signal',
            'affect_valid': False,
            'affect_confidence': 0.0,
            'affect_factors': {'reason': 'insufficient_valid_frames'},
        }

    bpm = float(np.median(bpm_series))
    bpm_std = float(np.std(bpm_series)) if len(bpm_series) >= 2 else 0.0
    motion = float(np.median(motion_scores)) if motion_scores else 0.5
    conf = float(np.median(confidence_scores)) if confidence_scores else 0.0
    hrv_med = float(np.median(hrv_series)) if hrv_series else None
    rr_med = float(np.median(rr_series)) if rr_series else None

    elevated_stress = sum(1 for s in stress_states if s in ('Elevated', 'Recovery Needed')) 
    calm_stress = sum(1 for s in stress_states if s in ('Calm', 'Focused'))

    score_calm = 0.0
    score_restless = 0.0
    score_fatigued = 0.0
    score_elevated = 0.0

    if 55 <= bpm <= 85 and bpm_std < 6 and motion >= 0.65:
        score_calm += 0.4
    if hrv_med and hrv_med >= 35 and bpm_std < 8:
        score_calm += 0.25
    if rr_med and 10 <= rr_med <= 18:
        score_calm += 0.15
    if calm_stress > elevated_stress:
        score_calm += 0.2

    if bpm_std > 12 or motion < 0.45:
        score_restless += 0.45
    if motion < 0.5 and bpm_std > 8:
        score_restless += 0.25

    if bpm < 58 and bpm_std < 5 and motion >= 0.55:
        score_fatigued += 0.35
    if hrv_med and hrv_med < 25:
        score_fatigued += 0.2

    if bpm > 95 or bpm_std > 14 or elevated_stress > calm_stress:
        score_elevated += 0.4
    if rr_med and rr_med > 20:
        score_elevated += 0.15

    scores = {
        'Calm': score_calm,
        'Relaxed': score_calm * 0.85 + (0.15 if motion >= 0.7 else 0),
        'Focused': score_calm * 0.6 + (0.3 if 65 <= bpm <= 90 and bpm_std < 7 else 0),
        'Elevated': score_elevated,
        'Fatigued': score_fatigued,
        'Restless': score_restless,
        'Recovery State': 0.25 if elevated_stress and calm_stress > 0 and bpm_std < 10 else 0.0,
    }
    best = max(scores, key=scores.get)
    best_score = scores[best]
    if best_score < 0.25:
        label = 'Insufficient signal'
        valid = False
    else:
        label = best
        valid = conf >= 0.3 and session_quality >= 0.2

    return {
        'affect_state': label,
        'affect_valid': valid,
        'affect_confidence': float(np.clip(best_score * conf, 0.0, 0.95)),
        'affect_factors': {
            'bpm_median': bpm,
            'bpm_variability': bpm_std,
            'motion': motion,
            'hrv_median': hrv_med,
            'rr_median': rr_med,
            'scores': scores,
        },
    }
