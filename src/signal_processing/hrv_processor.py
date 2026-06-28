"""HRV metrics from stabilized BPM / pulse interval history."""
from __future__ import annotations

from typing import Deque, Dict, List, Optional, Sequence

import numpy as np

from src.logger import get_logger

logger = get_logger(__name__)


class HrvProcessor:
    """Compute SDNN, RMSSD, and interval stability from BPM history."""

    def __init__(self, min_intervals: int = 3, max_intervals: int = 12):
        self.min_intervals = min_intervals
        self.max_intervals = max_intervals

    @staticmethod
    def _reject_ibi_outliers(ibis_sec: np.ndarray) -> np.ndarray:
        if len(ibis_sec) < 3:
            return ibis_sec
        med = float(np.median(ibis_sec))
        mad = float(np.median(np.abs(ibis_sec - med)) + 1e-6)
        z = np.abs(ibis_sec - med) / (1.4826 * mad)
        kept = ibis_sec[z < 3.5]
        return kept if len(kept) >= 2 else ibis_sec

    def compute(
        self,
        bpm_history: Sequence[float],
        *,
        signal_quality: float = 0.0,
        gate_confidence: float = 0.0,
    ) -> Dict:
        """Return HRV metrics or None values when signal is insufficient."""
        debug: Dict = {
            'sdnn': 0.0,
            'rmssd': 0.0,
            'variability_score': 0.0,
            'interval_stability': 0.0,
        }
        empty = {
            'hrv_ms': None,
            'hrv_valid': False,
            'sdnn_ms': None,
            'rmssd_ms': None,
            'bpm_variability': None,
            'variability_score': 0.0,
            'interval_stability': 0.0,
            'hrv_trend': 'insufficient',
            'hrv_debug': debug,
        }

        if len(bpm_history) < self.min_intervals or signal_quality < 0.12 or gate_confidence < 0.18:
            debug['reason'] = 'insufficient_history'
            return empty

        bpms = np.asarray(list(bpm_history)[-self.max_intervals :], dtype=np.float64)
        bpms = bpms[(bpms >= 45.0) & (bpms <= 180.0)]
        if len(bpms) < self.min_intervals:
            return empty

        ibis = 60.0 / np.clip(bpms, 1e-3, None)
        ibis = self._reject_ibi_outliers(ibis)
        if len(ibis) < 2:
            return empty

        sdnn_ms = float(np.std(ibis) * 1000.0)
        if len(ibis) >= 2:
            diff = np.diff(ibis)
            rmssd_ms = float(np.sqrt(np.mean(diff ** 2)) * 1000.0)
        else:
            rmssd_ms = 0.0

        bpm_var = float(np.std(bpms))
        variability_score = float(np.clip(sdnn_ms / 120.0, 0.0, 1.0))
        interval_stability = float(np.clip(1.0 - bpm_var / 15.0, 0.0, 1.0))

        hrv_valid = sdnn_ms >= 4.0 and sdnn_ms <= 200.0 and interval_stability >= 0.22
        trend = 'stable' if bpm_var < 4.0 else 'unstable'

        debug.update({
            'sdnn': sdnn_ms,
            'rmssd': rmssd_ms,
            'variability_score': variability_score,
            'interval_stability': interval_stability,
        })
        logger.info(
            'HRV_DEBUG sdnn=%.1f rmssd=%.1f variability_score=%.3f interval_stability=%.3f',
            sdnn_ms,
            rmssd_ms,
            variability_score,
            interval_stability,
        )
        return {
            'hrv_ms': sdnn_ms if hrv_valid else None,
            'hrv_valid': hrv_valid,
            'sdnn_ms': sdnn_ms if hrv_valid else None,
            'rmssd_ms': rmssd_ms if hrv_valid else None,
            'bpm_variability': bpm_var,
            'variability_score': variability_score,
            'interval_stability': interval_stability,
            'hrv_trend': trend,
            'hrv_debug': debug,
        }
