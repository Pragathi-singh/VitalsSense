"""Session-level FFT peak tracking for temporal spectral continuity."""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from src.logger import get_logger
from src.signal_processing.signal_processor import SignalProcessor

logger = get_logger(__name__)


class SessionFftTracker:
    """Track FFT peaks across windows; reject subharmonic collapse and require persistence."""

    def __init__(self) -> None:
        self.previous_fft_bpm: Optional[float] = None
        self.stable_reference_bpm: Optional[float] = None
        self._candidate_history: Deque[float] = deque(maxlen=4)

    def reset(self) -> None:
        self.previous_fft_bpm = None
        self.stable_reference_bpm = None
        self._candidate_history.clear()

    def set_reference(self, bpm: Optional[float]) -> None:
        if bpm is not None and 48.0 <= bpm <= 180.0:
            self.stable_reference_bpm = float(bpm)

    def _accept_bpm(self, candidate: float, debug: Dict) -> float:
        ref = self.stable_reference_bpm or self.previous_fft_bpm
        if ref and ref > 55.0 and candidate > 0 and candidate < 0.56 * ref:
            doubled = candidate * 2.0
            if 48.0 <= doubled <= 180.0 and debug.get('harmonic_score', 0.0) >= 0.25:
                debug['subharmonic_rejected'] = True
                return doubled
            if self.previous_fft_bpm is not None:
                debug['subharmonic_rejected'] = True
                return float(self.previous_fft_bpm)

        if self.previous_fft_bpm is not None and abs(candidate - self.previous_fft_bpm) > 22.0:
            self._candidate_history.append(candidate)
            if len(self._candidate_history) >= 2:
                recent = list(self._candidate_history)[-2:]
                if abs(recent[0] - recent[1]) < 6.0:
                    return candidate
            return float(self.previous_fft_bpm)

        return candidate

    def estimate(
        self,
        processor: SignalProcessor,
        signal_data: np.ndarray,
        *,
        ml_hint_bpm: Optional[float] = None,
    ) -> Tuple[float, float, Dict]:
        prior = self.stable_reference_bpm or self.previous_fft_bpm
        if prior is None and ml_hint_bpm is not None:
            prior = float(ml_hint_bpm)

        bpm, conf, debug = processor.estimate_heart_rate_from_fft(
            signal_data,
            prior_bpm=prior,
            previous_fft_bpm=self.previous_fft_bpm,
        )
        debug['previous_fft_bpm'] = float(self.previous_fft_bpm or 0.0)
        bpm = self._accept_bpm(float(bpm), debug)
        debug['current_fft_bpm'] = float(bpm)

        logger.info(
            'FFT_TRACK_DEBUG previous_fft_bpm=%.1f current_fft_bpm=%.1f selected_peak=%.3f rejected=%s',
            debug['previous_fft_bpm'],
            debug['current_fft_bpm'],
            debug.get('selected_frequency', 0.0),
            debug.get('rejected_peaks', []),
        )
        if bpm >= 48.0:
            self.previous_fft_bpm = float(bpm)
        return bpm, conf, debug
