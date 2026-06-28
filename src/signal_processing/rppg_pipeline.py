"""Temporal cleaning and rPPG extraction from ROI mean vectors."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import signal

from src.logger import get_logger

logger = get_logger(__name__)

# BGR channel indices in 9-D ROI vector: [forehead_bgr, left_bgr, right_bgr]
GREEN_WEIGHTS = np.array([0.08, 0.78, 0.14], dtype=np.float32)  # per-channel R,G,B weights → green-dominant


def extract_green_dominant_signal(window_means: np.ndarray) -> np.ndarray:
    """Weighted green-dominant rPPG trace from per-frame 9-D BGR region means."""
    w = np.asarray(window_means, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] != 9:
        raise ValueError('window_means must be (T, 9)')
    traces = []
    for start in (0, 3, 6):
        b, g, r = w[:, start], w[:, start + 1], w[:, start + 2]
        traces.append(GREEN_WEIGHTS[0] * b + GREEN_WEIGHTS[1] * g + GREEN_WEIGHTS[2] * r)
    return np.mean(np.stack(traces, axis=1), axis=1).astype(np.float32)


def clean_roi_temporal(window_means: np.ndarray, max_channel_delta: float = 12.0) -> np.ndarray:
    """Clamp sudden ROI intensity jumps (motion / lighting spikes)."""
    w = np.asarray(window_means, dtype=np.float32).copy()
    if len(w) < 2:
        return w
    for i in range(1, len(w)):
        delta = np.abs(w[i] - w[i - 1])
        jump = float(np.max(delta))
        if jump > max_channel_delta:
            w[i] = 0.88 * w[i - 1] + 0.12 * w[i]
        elif jump > max_channel_delta * 0.6:
            w[i] = 0.72 * w[i - 1] + 0.28 * w[i]
    return w


def rolling_mad_outliers(trace: np.ndarray, window: int = 15, k: float = 3.5) -> np.ndarray:
    """Rolling MAD mask for impulsive outliers."""
    x = np.asarray(trace, dtype=np.float32)
    n = len(x)
    mask = np.zeros(n, dtype=bool)
    if n < 7:
        return mask
    half = max(2, window // 2)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = x[lo:hi]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)) + 1e-6)
        if abs(x[i] - med) > k * 1.4826 * mad:
            mask[i] = True
    return mask


def interpolate_spikes(trace: np.ndarray, outlier_mask: np.ndarray) -> np.ndarray:
    """Linear interpolation across flagged spike samples."""
    x = np.asarray(trace, dtype=np.float32).copy()
    if not np.any(outlier_mask) or len(x) < 3:
        return x
    idx = np.arange(len(x))
    good = ~outlier_mask
    if np.sum(good) < 2:
        return x
    x[outlier_mask] = np.interp(idx[outlier_mask], idx[good], x[good]).astype(np.float32)
    return x


def fix_discontinuities(trace: np.ndarray, jump_thresh: float = 2.8) -> np.ndarray:
    """Smooth frame-to-frame steps that break pulse periodicity."""
    x = np.asarray(trace, dtype=np.float32).copy()
    if len(x) < 3:
        return x
    for i in range(1, len(x)):
        delta = float(x[i] - x[i - 1])
        if abs(delta) > jump_thresh:
            x[i] = 0.65 * x[i - 1] + 0.35 * x[i]
    return x


def adaptive_clip(trace: np.ndarray, scale: float = 2.4) -> np.ndarray:
    """Soft clip extreme values before spectral analysis."""
    x = np.asarray(trace, dtype=np.float32)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)) + 1e-6)
    limit = scale * 1.4826 * mad
    return np.clip(x, med - limit, med + limit).astype(np.float32)


def remove_impulsive_spikes(trace: np.ndarray, window: int = 5, z_thresh: float = 3.0) -> np.ndarray:
    """Hampel-style impulsive spike suppression."""
    x = np.asarray(trace, dtype=np.float32).copy()
    n = len(x)
    if n < 5:
        return x
    half = max(1, window // 2)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = x[lo:hi]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)) + 1e-6)
        if abs(x[i] - med) > z_thresh * 1.4826 * mad:
            x[i] = med
    return x


def clamp_signal_outliers(trace: np.ndarray, z_thresh: float = 3.2) -> np.ndarray:
    """Replace extreme sample spikes with local median."""
    x = np.asarray(trace, dtype=np.float32).copy()
    if len(x) < 5:
        return x
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)) + 1e-6)
    z = np.abs(x - med) / (1.4826 * mad)
    mask = z > z_thresh
    if np.any(mask):
        for idx in np.where(mask)[0]:
            lo = max(0, idx - 2)
            hi = min(len(x), idx + 3)
            x[idx] = float(np.median(x[lo:hi]))
    return x


def detrend_residual(trace: np.ndarray, window: int = 15) -> np.ndarray:
    """Remove slow baseline wander (illumination drift)."""
    x = np.asarray(trace, dtype=np.float32)
    n = len(x)
    if n < 7:
        return x - float(np.mean(x))
    win = min(window, n if n % 2 == 1 else n - 1)
    win = max(5, win | 1)
    if win >= n:
        win = n - 1 if (n - 1) % 2 == 1 else n - 2
    try:
        trend = signal.savgol_filter(x, win, 2, mode='interp')
    except Exception:
        trend = np.linspace(x[0], x[-1], n, dtype=np.float32)
    return (x - trend).astype(np.float32)


def rolling_zscore(trace: np.ndarray, window: int = 31) -> np.ndarray:
    """Rolling z-score normalization."""
    x = np.asarray(trace, dtype=np.float32)
    n = len(x)
    if n < 5:
        std = float(np.std(x)) + 1e-8
        return ((x - np.mean(x)) / std).astype(np.float32)
    win = min(window, n)
    if win % 2 == 0:
        win -= 1
    win = max(5, win)
    out = np.zeros_like(x)
    half = win // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = x[lo:hi]
        std = float(np.std(seg)) + 1e-8
        out[i] = (x[i] - float(np.mean(seg))) / std
    return np.clip(out, -3.0, 3.0).astype(np.float32)


def presmooth(trace: np.ndarray, window: int = 7) -> np.ndarray:
    """Light Savitzky-Golay smoothing before spectral analysis."""
    x = np.asarray(trace, dtype=np.float32)
    if len(x) < 7:
        return x
    win = min(window, len(x) if len(x) % 2 == 1 else len(x) - 1)
    win = max(5, win | 1)
    return signal.savgol_filter(x, win, 2, mode='interp').astype(np.float32)


def prepare_rppg_trace(window_means: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """Full temporal cleaning pipeline on ROI window → normalized pulse trace."""
    w = clean_roi_temporal(window_means, max_channel_delta=10.0)
    raw = extract_green_dominant_signal(w)
    mad_mask = rolling_mad_outliers(raw, window=13, k=3.2)
    raw = interpolate_spikes(raw, mad_mask)
    raw = remove_impulsive_spikes(raw)
    raw = clamp_signal_outliers(raw, z_thresh=2.8)
    raw = fix_discontinuities(raw)
    detrended = detrend_residual(raw)
    normalized = rolling_zscore(detrended)
    norm_mask = rolling_mad_outliers(normalized, window=9, k=2.9)
    normalized = interpolate_spikes(normalized, norm_mask)
    normalized = remove_impulsive_spikes(normalized, window=7, z_thresh=2.5)
    normalized = fix_discontinuities(normalized, jump_thresh=2.2)
    normalized = adaptive_clip(normalized)
    smoothed = presmooth(normalized)
    if len(smoothed) >= 7:
        smoothed = presmooth(smoothed, window=9)
    smoothed = adaptive_clip(smoothed, scale=2.6)
    stats = {
        'raw_variance': float(np.var(raw)),
        'detrended_variance': float(np.var(detrended)),
        'output_variance': float(np.var(smoothed)),
    }
    return smoothed, stats
