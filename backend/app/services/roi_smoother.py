"""Temporal ROI vector smoothing and motion metrics."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from src.logger import get_logger

logger = get_logger(__name__)


class RoiTemporalSmoother:
    """EMA-smooth 9-D ROI vectors and reject unstable frames."""

    def __init__(self, alpha: float = 0.65, max_vector_jump: float = 22.0):
        self.alpha = alpha
        self.max_vector_jump = max_vector_jump
        self._prev: Optional[np.ndarray] = None
        self._prev_box: Optional[np.ndarray] = None

    def smooth_vector(self, roi_means: np.ndarray) -> Tuple[np.ndarray, bool]:
        v = np.asarray(roi_means, dtype=np.float32).reshape(-1)
        if v.shape[0] != 9:
            return v, False
        if self._prev is None:
            self._prev = v.copy()
            return v, True
        jump = float(np.max(np.abs(v - self._prev)))
        if jump > self.max_vector_jump:
            v = (0.85 * self._prev + 0.15 * v).astype(np.float32)
        smoothed = (self.alpha * v + (1.0 - self.alpha) * self._prev).astype(np.float32)
        self._prev = smoothed.copy()
        return smoothed, jump <= self.max_vector_jump

    def update_box(self, face_box: Optional[np.ndarray]) -> Dict[str, float]:
        metrics = {'head_displacement': 0.0, 'roi_drift': 0.0}
        if face_box is None or len(face_box) != 4:
            return metrics
        box = np.asarray(face_box, dtype=np.float32)
        if self._prev_box is not None:
            dx = abs(box[0] - self._prev_box[0])
            dy = abs(box[1] - self._prev_box[1])
            size = max(1.0, float(self._prev_box[2] + self._prev_box[3]) / 2.0)
            metrics['head_displacement'] = float((dx + dy) / size)
            dw = abs(box[2] - self._prev_box[2]) / max(1.0, self._prev_box[2])
            dh = abs(box[3] - self._prev_box[3]) / max(1.0, self._prev_box[3])
            metrics['roi_drift'] = float((dw + dh) / 2.0)
        self._prev_box = box.copy()
        return metrics

    def reset(self) -> None:
        self._prev = None
        self._prev_box = None
