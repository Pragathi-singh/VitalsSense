"""Session-level smoothing for multi-vital outputs."""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional

import numpy as np

from src.signal_processing.wellness_metrics import WellnessAnalyzer


class SessionVitalsSmoother:
    """Temporal smoothing for RR, perfusion, and stress state labels."""

    def __init__(self) -> None:
        self._rr_history: Deque[float] = deque(maxlen=7)
        self._perfusion_history: Deque[float] = deque(maxlen=7)
        self.wellness = WellnessAnalyzer()

    def reset(self) -> None:
        self._rr_history.clear()
        self._perfusion_history.clear()
        self.wellness.reset()

    def apply(
        self,
        *,
        respiratory: Dict,
        hrv: Dict,
        perfusion: Dict,
        stress: Dict,
        signal_valid: bool,
        hr_valid: bool = False,
    ) -> Dict:
        out = {
            'respiratory_rate': None,
            'respiratory_valid': False,
            'respiratory_confidence': 0.0,
            'respiratory_quality': 0.0,
            'respiratory_trend': 'insufficient',
            'hrv_ms': None,
            'hrv_valid': False,
            'sdnn_ms': None,
            'rmssd_ms': None,
            'hrv_trend': 'insufficient',
            'perfusion_score': None,
            'perfusion_valid': False,
            'perfusion_percent': 0,
            'perfusion_trend': 'insufficient',
            'stress_state': 'Insufficient signal',
            'stress_score': None,
            'stress_valid': False,
            'stress_trend': 'insufficient',
        }

        if not signal_valid and not hr_valid:
            return out

        rr = respiratory.get('respiratory_rate')
        if rr is not None and (respiratory.get('respiratory_valid') or (hr_valid and rr > 0)):
            self._rr_history.append(float(rr))
            out['respiratory_rate'] = int(round(float(np.median(list(self._rr_history)))))
            out['respiratory_valid'] = True
            out['respiratory_confidence'] = float(respiratory.get('respiratory_confidence', 0.0))
            out['respiratory_quality'] = float(respiratory.get('respiratory_quality', 0.0))
            out['respiratory_trend'] = respiratory.get('respiratory_trend', 'stable')

        hrv_ms_val = hrv.get('hrv_ms') or hrv.get('sdnn_ms')
        if hrv.get('hrv_valid') or (hr_valid and hrv_ms_val is not None):
            out['hrv_ms'] = round(float(hrv_ms_val), 1)
            out['hrv_valid'] = True
            out['sdnn_ms'] = hrv.get('sdnn_ms')
            out['rmssd_ms'] = hrv.get('rmssd_ms')
            out['hrv_trend'] = hrv.get('hrv_trend', 'stable')

        perf = perfusion.get('perfusion_score')
        if perf is not None and (perfusion.get('perfusion_valid') or hr_valid):
            self._perfusion_history.append(float(perf))
            smoothed_p = float(np.median(list(self._perfusion_history)))
            out['perfusion_score'] = smoothed_p
            out['perfusion_valid'] = True
            out['perfusion_percent'] = int(round(smoothed_p * 100))
            out['perfusion_trend'] = perfusion.get('perfusion_trend', 'stable')

        state = stress.get('stress_state', 'Insufficient signal')
        if stress.get('stress_valid') or (hr_valid and state != 'Insufficient signal'):
            out['stress_state'] = state
            if stress.get('stress_score') is not None:
                out['stress_score'] = float(stress.get('stress_score', 0.0))
            out['stress_valid'] = stress.get('stress_valid', False) or hr_valid
            out['stress_trend'] = stress.get('stress_trend', 'stable')
        elif state:
            out['stress_state'] = state

        return out
