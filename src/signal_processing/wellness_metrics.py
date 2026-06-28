"""Wellness metrics: stress state and perfusion from real physiological signals."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.logger import get_logger

logger = get_logger(__name__)

STRESS_LABELS = ('Calm', 'Focused', 'Elevated', 'Recovery Needed', 'Insufficient signal')


class WellnessAnalyzer:
    """Confidence-weighted wellness inference without fake ML classification."""

    def __init__(self) -> None:
        self._stress_ema: float = 0.5
        self._last_label: str = 'Insufficient signal'
        self._label_streak: Dict[str, int] = {}

    def reset(self) -> None:
        self._stress_ema = 0.5
        self._last_label = 'Insufficient signal'
        self._label_streak.clear()

    @staticmethod
    def compute_perfusion(
        pulse_signal: np.ndarray,
        *,
        periodicity_score: float = 0.0,
        motion_score: float = 1.0,
        signal_quality: float = 0.0,
        spectral_confidence: float = 0.0,
    ) -> Dict:
        """Perfusion / circulation quality from amplitude and waveform consistency."""
        x = np.asarray(pulse_signal, dtype=np.float32)
        if len(x) < 10 or signal_quality < 0.12:
            return {
                'perfusion_score': None,
                'perfusion_valid': False,
                'perfusion_percent': 0,
                'perfusion_trend': 'insufficient',
                'perfusion_debug': {'reason': 'insufficient_signal'},
            }

        amp = float(np.std(x))
        amp_norm = float(np.clip(amp / (np.median(np.abs(x)) + 1e-6), 0.0, 3.0) / 3.0)
        consistency = float(np.clip(periodicity_score, 0.0, 1.0))
        spectral = float(np.clip(spectral_confidence, 0.0, 1.0))
        motion = float(np.clip(motion_score, 0.0, 1.0))

        score = float(np.clip(
            0.30 * amp_norm + 0.30 * consistency + 0.25 * spectral + 0.15 * motion,
            0.0,
            1.0,
        ))
        score *= float(np.clip(signal_quality + 0.15, 0.0, 1.0))
        valid = score >= 0.22 and motion >= 0.35
        trend = 'stable' if score >= 0.55 and consistency >= 0.5 else (
            'improving' if score >= 0.45 else 'decreasing'
        )

        return {
            'perfusion_score': score if valid else None,
            'perfusion_valid': valid,
            'perfusion_percent': int(round(score * 100)) if valid else 0,
            'perfusion_trend': trend if valid else 'insufficient',
            'perfusion_debug': {
                'amplitude_norm': amp_norm,
                'consistency': consistency,
                'spectral': spectral,
                'motion': motion,
            },
        }

    def infer_stress_state(
        self,
        *,
        heart_rate: Optional[float],
        hrv_sdnn: Optional[float],
        respiratory_rate: Optional[float],
        bpm_stability: float,
        respiratory_stability: float,
        motion_score: float,
        signal_quality: float,
        confidence: float,
    ) -> Dict:
        """Map real vitals to Calm / Focused / Elevated / Recovery Needed."""
        if heart_rate is None or signal_quality < 0.15 or confidence < 0.20 or motion_score < 0.30:
            self._last_label = 'Insufficient signal'
            return {
                'stress_state': 'Insufficient signal',
                'stress_score': None,
                'stress_valid': False,
                'stress_trend': 'insufficient',
                'stress_confidence': 0.0,
            }

        hr = float(heart_rate)
        hrv = float(hrv_sdnn) if hrv_sdnn is not None else 40.0
        rr = float(respiratory_rate) if respiratory_rate is not None else 14.0

        hr_load = float(np.clip((hr - 62.0) / 35.0, 0.0, 1.0))
        hrv_calm = float(np.clip(hrv / 80.0, 0.0, 1.0))
        rr_elev = float(np.clip((rr - 16.0) / 10.0, 0.0, 1.0))
        instability = float(np.clip(1.0 - 0.5 * (bpm_stability + respiratory_stability), 0.0, 1.0))

        stress_index = float(np.clip(
            0.35 * hr_load + 0.25 * (1.0 - hrv_calm) + 0.20 * rr_elev + 0.20 * instability,
            0.0,
            1.0,
        ))
        stress_index = stress_index * float(np.clip(1.0 - motion_score * 0.15, 0.7, 1.0))

        self._stress_ema = 0.82 * self._stress_ema + 0.18 * stress_index
        smoothed = self._stress_ema

        if smoothed < 0.28 and hrv_calm >= 0.45:
            candidate = 'Calm'
        elif smoothed < 0.48 and hr_load < 0.45:
            candidate = 'Focused'
        elif smoothed < 0.72:
            candidate = 'Elevated'
        else:
            candidate = 'Recovery Needed'

        self._label_streak[candidate] = self._label_streak.get(candidate, 0) + 1
        for label in list(self._label_streak.keys()):
            if label != candidate:
                self._label_streak[label] = 0
        if self._label_streak[candidate] < 1:
            candidate = self._last_label if self._last_label in STRESS_LABELS else candidate
        self._last_label = candidate

        trend = 'stable' if abs(stress_index - smoothed) < 0.08 else (
            'decreasing' if stress_index < smoothed else 'unstable'
        )
        stress_conf = float(np.clip(confidence * signal_quality * motion_score, 0.0, 1.0))

        return {
            'stress_state': candidate,
            'stress_score': smoothed,
            'stress_valid': stress_conf >= 0.22,
            'stress_trend': trend,
            'stress_confidence': stress_conf,
        }
