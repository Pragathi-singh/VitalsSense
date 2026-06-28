"""Respiratory rate estimation from rPPG waveform modulation."""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple

import numpy as np
from scipy import signal

from src.logger import get_logger

logger = get_logger(__name__)

RESP_LOW_HZ = 0.1
RESP_HIGH_HZ = 0.5
MIN_RR = 6.0
MAX_RR = 30.0
TARGET_REST_MIN = 10.0
TARGET_REST_MAX = 22.0


class RespiratoryProcessor:
    """Extract respiratory rate from baseline wander and amplitude envelope."""

    def __init__(self, fps: float = 8.0, smooth_window: int = 5):
        self.fps = float(max(fps, 3.0))
        self.smooth_window = smooth_window
        self._rr_history: Deque[float] = deque(maxlen=smooth_window)
        self._previous_rr: Optional[float] = None

    def set_fps(self, fps: float) -> None:
        self.fps = float(max(fps, 3.0))

    @staticmethod
    def _envelope(trace: np.ndarray, fps: float) -> np.ndarray:
        x = np.asarray(trace, dtype=np.float32)
        win = max(3, int(fps * 0.8) | 1)
        if len(x) < win + 2:
            return np.abs(x - np.mean(x))
        try:
            env = signal.savgol_filter(np.abs(x - np.mean(x)), win, 2, mode='interp')
        except Exception:
            env = np.abs(x - np.mean(x))
        return env.astype(np.float32)

    def _respiratory_fft(
        self,
        mod_signal: np.ndarray,
        prior_rr: Optional[float] = None,
    ) -> Tuple[float, float, float, Dict]:
        n = len(mod_signal)
        debug: Dict = {
            'respiratory_peak': 0.0,
            'rr_bpm': 0.0,
            'respiratory_confidence': 0.0,
            'respiratory_quality': 0.0,
        }
        if n < 16:
            return 0.0, 0.0, 0.0, debug

        x = mod_signal - float(np.mean(mod_signal))
        x = x * np.hanning(n).astype(np.float32)
        freqs = np.fft.rfftfreq(n, 1.0 / self.fps)
        mags = np.abs(np.fft.rfft(x)) / max(n, 1)

        mask = (freqs >= RESP_LOW_HZ) & (freqs <= RESP_HIGH_HZ)
        if not np.any(mask):
            return 0.0, 0.0, 0.0, debug

        freqs_r = freqs[mask]
        mags_r = mags[mask]
        peak_idx = int(np.argmax(mags_r))
        peak_hz = float(freqs_r[peak_idx])
        peak_mag = float(mags_r[peak_idx])
        rr = float(np.clip(peak_hz * 60.0, MIN_RR, MAX_RR))

        if prior_rr and prior_rr > 0:
            if rr < 0.55 * prior_rr and 2.0 * peak_hz <= RESP_HIGH_HZ:
                alt_hz = 2.0 * peak_hz
                alt_idx = int(np.argmin(np.abs(freqs_r - alt_hz)))
                if mags_r[alt_idx] >= 0.35 * peak_mag:
                    peak_hz = float(freqs_r[alt_idx])
                    rr = float(np.clip(peak_hz * 60.0, MIN_RR, MAX_RR))

        band_floor = float(np.median(mags_r)) + 1e-8
        prominence = peak_mag / band_floor
        band_power = float(np.sum(mags_r ** 2)) + 1e-8
        conf = float(np.clip(0.55 * (prominence / (1.0 + prominence)) + 0.45 * (peak_mag ** 2 / band_power), 0.0, 1.0))
        quality = conf
        if TARGET_REST_MIN <= rr <= TARGET_REST_MAX:
            quality = float(np.clip(quality + 0.12, 0.0, 1.0))

        debug.update({
            'respiratory_peak': peak_hz,
            'rr_bpm': rr,
            'respiratory_confidence': conf,
            'respiratory_quality': quality,
        })
        return rr, conf, quality, debug

    def estimate(
        self,
        pulse_signal: np.ndarray,
        *,
        baseline_trace: Optional[np.ndarray] = None,
        prior_rr: Optional[float] = None,
        signal_quality: float = 0.0,
        gate_confidence: float = 0.0,
    ) -> Dict:
        """
        Estimate respiratory rate from filtered rPPG trace.
        Returns dict with respiratory_rate (or None), valid flag, and debug fields.
        """
        pulse = np.asarray(pulse_signal, dtype=np.float32)
        if len(pulse) < 16 or signal_quality < 0.12 or gate_confidence < 0.18:
            return {
                'respiratory_rate': None,
                'respiratory_valid': False,
                'respiratory_confidence': 0.0,
                'respiratory_quality': 0.0,
                'respiratory_trend': 'insufficient',
                'resp_debug': {'reason': 'insufficient_signal'},
            }

        envelope = self._envelope(pulse, self.fps)
        baseline = np.asarray(baseline_trace, dtype=np.float32) if baseline_trace is not None else pulse
        try:
            low_norm = RESP_LOW_HZ / (self.fps / 2.0)
            high_norm = min(0.99, RESP_HIGH_HZ / (self.fps / 2.0))
            b, a = signal.butter(2, [low_norm, high_norm], btype='band')
            wander = signal.filtfilt(b, a, baseline).astype(np.float32)
        except Exception:
            wander = baseline - float(np.mean(baseline))

        combined = 0.55 * envelope + 0.45 * wander
        rr, conf, quality, debug = self._respiratory_fft(combined, prior_rr=prior_rr or self._previous_rr)

        if rr < MIN_RR or rr > MAX_RR:
            debug['reason'] = 'physiological_reject'
            return {
                'respiratory_rate': None,
                'respiratory_valid': False,
                'respiratory_confidence': conf,
                'respiratory_quality': 0.0,
                'respiratory_trend': 'insufficient',
                'resp_debug': debug,
            }

        self._rr_history.append(rr)
        smoothed_rr = float(np.median(list(self._rr_history)))
        if self._previous_rr is not None:
            max_step = 2.5
            delta = smoothed_rr - self._previous_rr
            if abs(delta) > max_step:
                smoothed_rr = self._previous_rr + float(np.sign(delta) * max_step)
        self._previous_rr = smoothed_rr

        trend = 'stable'
        if len(self._rr_history) >= 3:
            spread = float(np.std(list(self._rr_history)))
            trend = 'stable' if spread < 2.5 else 'unstable'

        debug['rr_bpm'] = smoothed_rr
        logger.info(
            'RESP_DEBUG respiratory_peak=%.3f rr_bpm=%.1f respiratory_confidence=%.3f respiratory_quality=%.3f',
            debug.get('respiratory_peak', 0.0),
            smoothed_rr,
            conf,
            quality,
        )
        return {
            'respiratory_rate': smoothed_rr,
            'respiratory_valid': conf >= 0.20 and quality >= 0.18 and MIN_RR <= smoothed_rr <= MAX_RR,
            'respiratory_confidence': conf,
            'respiratory_quality': quality,
            'respiratory_trend': trend,
            'resp_debug': debug,
        }
