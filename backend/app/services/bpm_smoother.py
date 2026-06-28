"""Temporal BPM stabilization from real ML outputs only (no fabrication)."""
from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from src.logger import get_logger

logger = get_logger(__name__)


class SessionBpmSmoother:
    """Weighted rolling median + inertia + anti-oscillation velocity limits."""

    def __init__(
        self,
        hold_frames: int = 24,
        max_velocity_bpm: float = 2.5,
        max_velocity_high_conf: float = 4.0,
        ema_alpha: float = 0.10,
        median_window: int = 11,
        high_conf_threshold: float = 0.78,
    ):
        self.hold_frames = hold_frames
        self.max_velocity_bpm = max_velocity_bpm
        self.max_velocity_high_conf = max_velocity_high_conf
        self.ema_alpha = ema_alpha
        self.median_window = median_window
        self.high_conf_threshold = high_conf_threshold
        self.raw_history: Deque[Tuple[float, float]] = deque(maxlen=median_window)
        self.delta_history: Deque[float] = deque(maxlen=4)
        self.last_valid_bpm: Optional[float] = None
        self.last_valid_confidence: float = 0.0
        self.last_ml_bpm: Optional[float] = None
        self.display_bpm: Optional[float] = None
        self.invalid_streak: int = 0
        self.valid_streak: int = 0
        self._last_update_ts: Optional[float] = None
        self._velocity_ema: float = 0.0

    @staticmethod
    def _weighted_median(values: List[float], weights: List[float]) -> float:
        if not values:
            return 0.0
        v = np.asarray(values, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        w = np.clip(w, 1e-6, None)
        order = np.argsort(v)
        v = v[order]
        w = w[order]
        cum = np.cumsum(w) / float(np.sum(w))
        idx = int(np.searchsorted(cum, 0.5))
        idx = min(idx, len(v) - 1)
        return float(v[idx])

    def _stability_score(self) -> float:
        if len(self.raw_history) < 3:
            return 0.5
        vals = [r for r, _ in self.raw_history]
        spread = float(np.std(vals))
        return float(np.clip(1.0 - spread / 8.0, 0.0, 1.0))

    def _velocity_limit(self, candidate: float, dt_sec: float, confidence: float) -> float:
        if self.display_bpm is None:
            return candidate
        dt_sec = float(np.clip(dt_sec, 0.05, 2.0))
        if confidence >= self.high_conf_threshold:
            limit_per_sec = self.max_velocity_high_conf * 0.75
        else:
            limit_per_sec = self.max_velocity_bpm
        max_delta = limit_per_sec * dt_sec
        delta = candidate - self.display_bpm
        if abs(delta) > max_delta:
            return self.display_bpm + float(np.sign(delta) * max_delta)
        return candidate

    def _anti_oscillation_scale(self, candidate: float) -> float:
        if self.display_bpm is None:
            return candidate
        delta = candidate - self.display_bpm
        self.delta_history.append(delta)
        if len(self.delta_history) < 3:
            return candidate
        d = list(self.delta_history)[-3:]
        sign_flips = (d[0] * d[1] < 0) and (d[1] * d[2] < 0)
        if sign_flips:
            return self.display_bpm + 0.35 * delta
        return candidate

    def _smooth_raw(
        self,
        raw_bpm: float,
        confidence: float,
        dt_sec: float,
        fft_bpm: Optional[float] = None,
    ) -> float:
        weight = float(np.clip(confidence, 0.3, 1.0))
        if fft_bpm is not None and self.display_bpm is not None:
            if abs(fft_bpm - raw_bpm) > 18.0 and abs(fft_bpm - self.display_bpm) < abs(raw_bpm - self.display_bpm):
                raw_bpm = 0.65 * raw_bpm + 0.35 * fft_bpm
        self.raw_history.append((float(raw_bpm), weight))
        values = [r for r, _ in self.raw_history]
        weights = [w for _, w in self.raw_history]
        median_bpm = self._weighted_median(values, weights)
        limited = self._velocity_limit(median_bpm, dt_sec, confidence)
        limited = self._anti_oscillation_scale(limited)

        if self.display_bpm is None:
            self.display_bpm = limited
        else:
            alpha = self.ema_alpha if confidence < self.high_conf_threshold else self.ema_alpha * 0.7
            self.display_bpm = float(alpha * limited + (1.0 - alpha) * self.display_bpm)

        if dt_sec > 0:
            inst_vel = abs(raw_bpm - self.display_bpm) / dt_sec
            self._velocity_ema = 0.75 * self._velocity_ema + 0.25 * inst_vel
        return self.display_bpm

    def apply(
        self,
        *,
        bpm: Optional[float],
        confidence: float,
        ml_bpm: Optional[float],
        valid_now: bool,
        signal_valid: bool,
        motion_score: float = 1.0,
        dt_sec: float = 0.2,
        fft_bpm: Optional[float] = None,
    ) -> Tuple[Optional[float], float, bool, str, Dict[str, float]]:
        """Returns (display_bpm, display_confidence, display_valid, note, debug)."""
        now = time.time()
        if self._last_update_ts is not None and dt_sec <= 0:
            dt_sec = max(0.05, now - self._last_update_ts)
        self._last_update_ts = now

        stability = self._stability_score()
        raw = float(ml_bpm) if ml_bpm is not None else (float(bpm) if bpm is not None else 0.0)
        debug: Dict[str, float] = {
            'raw_bpm': raw,
            'stabilized_bpm': float(self.display_bpm) if self.display_bpm is not None else 0.0,
            'bpm_velocity': float(self._velocity_ema),
            'stability_score': stability,
            'confidence': confidence,
            'bpm_delta': 0.0,
        }

        if valid_now and bpm is not None:
            self.valid_streak += 1
            self.invalid_streak = 0
            conf = float(confidence) * float(np.clip(0.55 + 0.45 * motion_score, 0.4, 1.0))
            conf = float(np.clip(conf + 0.15 * stability, 0.0, 1.0))
            if confidence < 0.45:
                conf *= 0.85
            smoothed = self._smooth_raw(raw, conf, dt_sec, fft_bpm=fft_bpm)
            self.last_valid_bpm = smoothed
            self.last_valid_confidence = conf
            self.last_ml_bpm = raw
            debug['stabilized_bpm'] = smoothed
            debug['bpm_delta'] = abs(raw - smoothed)
            logger.info(
                'STABILITY_DEBUG raw_bpm=%.1f stabilized_bpm=%.1f bpm_velocity=%.2f stability_score=%.3f',
                raw,
                smoothed,
                debug['bpm_velocity'],
                stability,
            )
            return smoothed, conf, True, 'live_ml', debug

        self.invalid_streak += 1
        self.valid_streak = 0

        if signal_valid and self.display_bpm is not None and self.invalid_streak <= self.hold_frames:
            decay = max(0.6, 1.0 - self.invalid_streak * 0.025)
            held_conf = float(self.last_valid_confidence * decay * np.clip(motion_score, 0.5, 1.0))
            debug['stabilized_bpm'] = float(self.display_bpm)
            return self.display_bpm, held_conf, True, 'held_last_valid_ml', debug

        debug['stabilized_bpm'] = 0.0
        return None, confidence, False, 'no_valid_ml', debug
