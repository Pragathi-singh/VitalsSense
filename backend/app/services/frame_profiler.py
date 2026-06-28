"""Lightweight per-request stage timer for live predict profiling."""
from __future__ import annotations

import time
from typing import Dict, Optional

from src.logger import get_logger

logger = get_logger(__name__)


class FrameProfiler:
    """Accumulates stage timings (milliseconds) for one predict request."""

    def __init__(self, session_id: Optional[str] = None, frame_index: int = 0):
        self.session_id = session_id or 'nosession'
        self.frame_index = frame_index
        self._t0 = time.perf_counter()
        self._last = self._t0
        self.stages: Dict[str, float] = {}

    def mark(self, stage: str) -> None:
        now = time.perf_counter()
        self.stages[stage] = (now - self._last) * 1000.0
        self._last = now

    def total_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def log_summary(self) -> None:
        total = self.total_ms()
        parts = ' '.join(f'{k}={v:.1f}ms' for k, v in self.stages.items())
        logger.info(
            'TOTAL_FRAME_PROCESSING_MS session=%s frame=%s total=%.1f %s',
            self.session_id,
            self.frame_index,
            total,
            parts,
        )
