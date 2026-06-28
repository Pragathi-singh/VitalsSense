"""Advanced signal processing for rPPG"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.fftpack import fft, fftfreq

from src.logger import get_logger

logger = get_logger(__name__)


class SignalProcessor:
    """Process and analyze physiological signals."""

    def __init__(self, fps: float = 30.0, bandpass_low: float = 0.8, bandpass_high: float = 3.0):
        self.fps = float(max(fps, 3.0))
        self.nyquist = self.fps / 2.0
        self.bandpass_low = float(max(0.05, min(bandpass_low, self.nyquist * 0.2)))
        self.bandpass_high = float(min(bandpass_high, self.nyquist * 0.95))
        if self.bandpass_high <= self.bandpass_low:
            self.bandpass_high = min(self.nyquist * 0.95, self.bandpass_low + 0.5)
        low_norm = self.bandpass_low / self.nyquist
        high_norm = self.bandpass_high / self.nyquist
        low_norm = float(np.clip(low_norm, 1e-4, 0.99))
        high_norm = float(np.clip(high_norm, low_norm + 1e-4, 0.99))
        self.butter_b, self.butter_a = signal.butter(4, [low_norm, high_norm], btype="band")

    @staticmethod
    def robust_normalize(signal_data: np.ndarray) -> np.ndarray:
        """Normalize a signal with median/IQR scaling and clipping."""
        signal_data = np.asarray(signal_data, dtype=np.float32)
        median = np.median(signal_data)
        q75, q25 = np.percentile(signal_data, [75, 25])
        scale = max(q75 - q25, 1e-6)
        return np.clip((signal_data - median) / scale, -5.0, 5.0)

    def extract_green_channel(self, roi_sequence: np.ndarray) -> np.ndarray:
        """Extract frame-wise green intensity from a ROI sequence."""
        if roi_sequence.ndim != 4 or roi_sequence.shape[3] != 3:
            raise ValueError("Input must be (T, H, W, 3) array")
        return roi_sequence[:, :, :, 1].mean(axis=(1, 2)).astype(np.float32)

    def chrom_algorithm(self, roi_sequence: np.ndarray) -> np.ndarray:
        """Vectorized CHROM signal extraction."""
        if roi_sequence.ndim != 4 or roi_sequence.shape[3] != 3:
            raise ValueError("Input must be (T, H, W, 3) array")

        frame_means = roi_sequence.mean(axis=(1, 2)).astype(np.float32)
        b = frame_means[:, 0]
        g = frame_means[:, 1]
        r = frame_means[:, 2]
        color_stack = np.stack([r, g, b], axis=1)
        color_stack = color_stack / (np.mean(color_stack, axis=0, keepdims=True) + 1e-8)

        xs = 3.0 * color_stack[:, 0] - 2.0 * color_stack[:, 1]
        ys = 1.5 * color_stack[:, 0] + color_stack[:, 1] - 1.5 * color_stack[:, 2]
        alpha = np.std(xs) / (np.std(ys) + 1e-8)
        return (xs - alpha * ys).astype(np.float32)

    def pos_algorithm(self, roi_sequence: np.ndarray) -> np.ndarray:
        """Vectorized POS signal extraction."""
        if roi_sequence.ndim != 4 or roi_sequence.shape[3] != 3:
            raise ValueError("Input must be (T, H, W, 3) array")

        frame_means = roi_sequence.mean(axis=(1, 2)).astype(np.float32)
        b = frame_means[:, 0]
        g = frame_means[:, 1]
        r = frame_means[:, 2]
        color_stack = np.stack([r, g, b], axis=1)
        color_stack = color_stack / (np.mean(color_stack, axis=0, keepdims=True) + 1e-8)

        s1 = color_stack[:, 1] - color_stack[:, 2]
        s2 = color_stack[:, 1] + color_stack[:, 2] - 2.0 * color_stack[:, 0]
        alpha = np.std(s1) / (np.std(s2) + 1e-8)
        return (s1 + alpha * s2).astype(np.float32)

    def apply_butterworth_filter(self, signal_data: np.ndarray) -> np.ndarray:
        """Apply a stable bandpass Butterworth filter."""
        signal_data = np.asarray(signal_data, dtype=np.float32)
        if len(signal_data) < max(len(self.butter_a), len(self.butter_b)) * 3:
            return signal_data
        return signal.filtfilt(self.butter_b, self.butter_a, signal_data).astype(np.float32)

    def detrend_signal(self, signal_data: np.ndarray, method: str = "savgol", window_length: int = 31) -> np.ndarray:
        """Detrend a signal with a short-window safe fallback."""
        signal_data = np.asarray(signal_data, dtype=np.float32)
        if method == "savgol":
            if len(signal_data) < 5:
                return signal_data - np.mean(signal_data)
            if window_length > len(signal_data):
                window_length = len(signal_data) if len(signal_data) % 2 == 1 else len(signal_data) - 1
            if window_length < 5:
                window_length = 5 if len(signal_data) >= 5 else (len(signal_data) | 1)
            return signal.savgol_filter(signal_data, window_length, 3).astype(np.float32)
        if method == "linear":
            x = np.arange(len(signal_data))
            z = np.polyfit(x, signal_data, 1)
            p = np.poly1d(z)
            return (signal_data - p(x)).astype(np.float32)
        return signal.detrend(signal_data, type="linear").astype(np.float32)

    def fuse_signals(self, green_signal: np.ndarray, chrom_signal: np.ndarray, pos_signal: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Adaptively fuse candidate rPPG signals using quality-based weights."""
        candidates = {
            "green": self.robust_normalize(green_signal),
            "chrom": self.robust_normalize(chrom_signal),
            "pos": self.robust_normalize(pos_signal),
        }
        qualities = {name: float(self.compute_signal_quality(candidate)) for name, candidate in candidates.items()}
        weights = np.array([max(qualities[name], 1e-3) ** 2 for name in ["green", "chrom", "pos"]], dtype=np.float32)
        weights /= np.sum(weights) + 1e-8
        fused = sum(weights[i] * candidates[name] for i, name in enumerate(["green", "chrom", "pos"]))
        return fused.astype(np.float32), qualities

    def compute_fft_spectrum(
        self,
        signal_data: np.ndarray,
        apply_window: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute FFT spectrum (optional Hann window) and return positive frequencies only."""
        signal_data = np.asarray(signal_data, dtype=np.float32)
        n = len(signal_data)
        if n < 8:
            return np.array([]), np.array([])
        x = signal_data - float(np.mean(signal_data))
        if apply_window:
            x = x * np.hanning(n).astype(np.float32)
        fft_values = fft(x)
        frequencies = fftfreq(n, 1 / self.fps)
        magnitudes = np.abs(fft_values) / max(n, 1)
        positive_idx = frequencies > 0
        return frequencies[positive_idx], magnitudes[positive_idx]

    @staticmethod
    def _mag_near(freqs: np.ndarray, mags: np.ndarray, target_hz: float) -> float:
        if len(freqs) == 0:
            return 0.0
        idx = int(np.argmin(np.abs(freqs - target_hz)))
        return float(mags[idx])

    def estimate_heart_rate_from_fft(
        self,
        signal_data: np.ndarray,
        *,
        prior_bpm: Optional[float] = None,
        previous_fft_bpm: Optional[float] = None,
    ) -> Tuple[float, float, Dict[str, float]]:
        """
        Harmonic-aware FFT peak selection with respiratory suppression and subharmonic rejection.
        Returns (bpm, confidence, debug_dict).
        """
        freqs, mags = self.compute_fft_spectrum(signal_data, apply_window=True)
        min_cardiac_hz = 0.95
        resp_mask = (freqs >= 0.1) & (freqs <= 0.5)
        resp_power = float(np.sum(mags[resp_mask] ** 2)) if np.any(resp_mask) else 0.0

        cardiac_mask = (freqs >= min_cardiac_hz) & (freqs <= self.bandpass_high)
        freqs_c = freqs[cardiac_mask]
        mags_c = mags[cardiac_mask]

        debug: Dict = {
            'dominant_frequency_hz': 0.0,
            'fft_bpm': 0.0,
            'peak_power': 0.0,
            'spectral_confidence': 0.0,
            'nyquist_hz': float(self.nyquist),
            'selected_peak': 0.0,
            'selected_frequency': 0.0,
            'primary_peak': 0.0,
            'harmonic_peak': 0.0,
            'harmonic_score': 0.0,
            'subharmonic_rejected': False,
            'rejected_peaks': [],
        }

        if len(mags_c) == 0:
            return 0.0, 0.0, debug

        reference_bpm = prior_bpm or previous_fft_bpm
        rejected: List[float] = []
        candidates: List[Tuple[float, float, float, float, float]] = []

        for idx in np.argsort(mags_c)[-10:][::-1]:
            f_primary = float(freqs_c[idx])
            mag_primary = float(mags_c[idx])
            bpm_primary = f_primary * 60.0
            if bpm_primary < 48.0 or bpm_primary > 180.0:
                rejected.append(bpm_primary)
                continue

            f_selected = f_primary
            mag_selected = mag_primary
            harmonic_score = 0.0
            f_harmonic = 2.0 * f_primary
            mag_harmonic = self._mag_near(freqs, mags, f_harmonic)

            promote_double = (
                f_harmonic <= self.bandpass_high
                and mag_harmonic >= 0.34 * mag_primary
                and (
                    bpm_primary < 58.0
                    or (reference_bpm and abs(2.0 * bpm_primary - reference_bpm) < abs(bpm_primary - reference_bpm) * 0.85)
                    or (previous_fft_bpm and abs(2.0 * bpm_primary - previous_fft_bpm) < abs(bpm_primary - previous_fft_bpm) * 0.85)
                )
            )
            if promote_double:
                f_selected = f_harmonic
                mag_selected = mag_harmonic
                harmonic_score = float(mag_harmonic / (mag_primary + 1e-8))
                debug['subharmonic_rejected'] = True
                rejected.append(bpm_primary)

            bpm_selected = f_selected * 60.0
            left = max(0, idx - 1)
            right = min(len(mags_c) - 1, idx + 1)
            neighbors = np.concatenate([mags_c[left:idx], mags_c[idx + 1 : right + 1]])
            if neighbors.size > 0 and mag_primary < float(np.max(neighbors)) * 1.06:
                rejected.append(bpm_selected)
                continue

            score = mag_selected * (1.0 + 0.25 * harmonic_score)
            if f_selected < min_cardiac_hz:
                score *= 0.06
                rejected.append(bpm_selected)
            score *= float(1.0 / (1.0 + 0.0008 * resp_power))

            if reference_bpm and reference_bpm > 0:
                dist = abs(bpm_selected - float(reference_bpm))
                score *= float(np.exp(-dist / 16.0))
                if dist > 32.0:
                    score *= 0.25
                if bpm_selected < 0.55 * reference_bpm and not promote_double:
                    score *= 0.15
                    rejected.append(bpm_selected)
            if previous_fft_bpm and previous_fft_bpm > 0:
                prev_dist = abs(bpm_selected - float(previous_fft_bpm))
                score *= float(np.exp(-prev_dist / 10.0))
                if bpm_selected < 0.52 * previous_fft_bpm and not promote_double:
                    score *= 0.12

            candidates.append((score, f_selected, mag_selected, bpm_selected, harmonic_score))

        if not candidates:
            peak_idx = int(np.argmax(mags_c))
            f = float(freqs_c[peak_idx])
            candidates = [(float(mags_c[peak_idx]), f, float(mags_c[peak_idx]), f * 60.0, 0.0)]

        score, peak_freq, peak_mag, heart_rate, harmonic_score = max(candidates, key=lambda c: c[0])

        if reference_bpm and heart_rate < 0.58 * reference_bpm:
            doubled = heart_rate * 2.0
            if 48.0 <= doubled <= 180.0:
                f_d = peak_freq * 2.0
                mag_d = self._mag_near(freqs, mags, f_d)
                if mag_d >= 0.3 * peak_mag:
                    heart_rate = doubled
                    peak_freq = f_d
                    peak_mag = mag_d
                    harmonic_score = max(harmonic_score, mag_d / (peak_mag + 1e-8))
                    debug['subharmonic_rejected'] = True

        primary_hz = peak_freq / 2.0 if debug.get('subharmonic_rejected') else peak_freq
        band_floor = float(np.median(mags_c)) + 1e-8
        prominence = peak_mag / band_floor
        band_power = float(np.sum(mags_c ** 2)) + 1e-8
        peak_power = float(peak_mag ** 2)
        spectral_conf = float(np.clip(
            0.4 * (prominence / (1.0 + prominence))
            + 0.35 * (peak_power / band_power)
            + 0.25 * min(harmonic_score, 1.5) / 1.5,
            0.0,
            1.0,
        ))

        debug.update({
            'dominant_frequency_hz': peak_freq,
            'selected_frequency': peak_freq,
            'selected_peak': peak_freq,
            'primary_peak': primary_hz,
            'harmonic_peak': peak_freq if debug.get('subharmonic_rejected') else 0.0,
            'harmonic_score': float(harmonic_score),
            'fft_bpm': heart_rate,
            'peak_power': peak_power,
            'spectral_confidence': spectral_conf,
            'rejected_peaks': [float(x) for x in rejected[:8]],
        })
        logger.info(
            'HARMONIC_DEBUG primary_peak=%.3f harmonic_peak=%.3f selected_frequency=%.3f '
            'harmonic_score=%.3f subharmonic_rejected=%s fft_bpm=%.1f',
            debug['primary_peak'],
            debug['harmonic_peak'],
            debug['selected_frequency'],
            debug['harmonic_score'],
            debug['subharmonic_rejected'],
            heart_rate,
        )
        return float(heart_rate), spectral_conf, debug

    def compute_periodicity_score(
        self,
        signal_data: np.ndarray,
        expected_bpm: Optional[float] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Normalized autocorrelation periodicity in the pulse band."""
        x = np.asarray(signal_data, dtype=np.float32)
        n = len(x)
        info: Dict[str, float] = {'periodicity_score': 0.0, 'autocorr_peak_lag': 0.0}
        if n < 24:
            return 0.0, info

        x = x - float(np.mean(x))
        std = float(np.std(x)) + 1e-8
        x = x / std
        ac = np.correlate(x, x, mode='full')
        ac = ac[n - 1 :]
        ac = ac / (ac[0] + 1e-8)

        min_lag = max(2, int(self.fps * 60.0 / 180.0))
        max_lag = min(n - 1, int(self.fps * 60.0 / 48.0))
        if max_lag <= min_lag:
            return 0.0, info

        segment = ac[min_lag : max_lag + 1]
        peak_idx = int(np.argmax(segment))
        peak_val = float(segment[peak_idx])
        lag = min_lag + peak_idx
        expected_lag = None
        if expected_bpm and expected_bpm > 0:
            expected_lag = int(round(self.fps * 60.0 / expected_bpm))
            if min_lag <= expected_lag <= max_lag:
                peak_val = max(peak_val, float(ac[expected_lag]) * 1.05)

        score = float(np.clip(peak_val, 0.0, 1.0))
        info.update({'periodicity_score': score, 'autocorr_peak_lag': float(lag)})
        return score, info

    def compute_enhanced_signal_quality(
        self,
        signal_data: np.ndarray,
        *,
        periodicity_score: float = 0.0,
        harmonic_score: float = 0.0,
        motion_score: float = 1.0,
        roi_stability: float = 1.0,
        bpm_stability: float = 0.5,
        spectral_confidence: float = 0.0,
    ) -> float:
        """Usability-oriented quality score targeting 65–85% at rest."""
        base = self.compute_signal_quality(signal_data)
        periodicity = float(np.clip(periodicity_score, 0.0, 1.0))
        harmonic = float(np.clip(harmonic_score / 1.2, 0.0, 1.0))
        motion = float(np.clip(motion_score, 0.0, 1.0))
        roi = float(np.clip(roi_stability, 0.0, 1.0))
        bpm_stable = float(np.clip(bpm_stability, 0.0, 1.0))
        spectral = float(np.clip(spectral_confidence, 0.0, 1.0))

        quality = (
            0.18 * base
            + 0.22 * periodicity
            + 0.16 * harmonic
            + 0.14 * spectral
            + 0.12 * motion
            + 0.10 * roi
            + 0.08 * bpm_stable
        )
        if periodicity >= 0.5 and motion >= 0.7 and roi >= 0.6:
            quality = max(quality, 0.62 + 0.2 * periodicity)
        if spectral >= 0.45 and bpm_stable >= 0.65:
            quality = max(quality, 0.68)
        return float(np.clip(quality, 0.0, 1.0))

    def compute_signal_quality(self, signal_data: np.ndarray) -> float:
        """Compute a conservative signal quality score in [0, 1]."""
        signal_data = np.asarray(signal_data, dtype=np.float32)
        if len(signal_data) < 5:
            return 0.0

        freqs, mags = self.compute_fft_spectrum(signal_data)
        band_mask = (freqs >= self.bandpass_low) & (freqs <= self.bandpass_high)
        if not np.any(band_mask):
            return 0.0

        band_mags = mags[band_mask]
        signal_power = float(np.sum(band_mags ** 2))
        noise_power = float(np.sum(mags[~band_mask] ** 2))
        snr = signal_power / (noise_power + 1e-8)
        peak_power = float(np.max(band_mags) ** 2)
        band_ratio = float(peak_power / (signal_power + 1e-8))
        prominence = float(np.max(band_mags) / (np.median(band_mags) + 1e-8))
        quality = 0.45 * (snr / (1.0 + snr)) + 0.30 * band_ratio + 0.25 * (prominence / (1.0 + prominence))
        return float(np.clip(quality, 0.0, 1.0))

    def adaptive_normalization(self, signal_data: np.ndarray) -> np.ndarray:
        """Normalize signal adaptively."""
        signal_data = np.asarray(signal_data, dtype=np.float32)
        mean = np.mean(signal_data)
        std = np.std(signal_data)
        if std > 0:
            return (signal_data - mean) / std
        return signal_data - mean

    @staticmethod
    def compute_composite_confidence(
        *,
        signal_variance: float,
        spectral_confidence: float,
        motion_score: float,
        roi_quality: float,
        temporal_consistency: float,
        bpm_stability_score: float = 0.5,
        illumination_stability: float = 1.0,
        periodicity_score: float = 0.5,
        harmonic_score: float = 0.0,
    ) -> float:
        """
        Usability-weighted confidence: high at rest with stable face/signal (target 70–90%).
        """
        var_score = float(np.clip(np.log1p(max(signal_variance, 0.0)) / 3.5, 0.0, 1.0))
        spectral = float(np.clip(spectral_confidence, 0.0, 1.0))
        motion = float(np.clip(motion_score, 0.0, 1.0))
        roi = float(np.clip(roi_quality, 0.0, 1.0))
        temporal = float(np.clip(temporal_consistency, 0.0, 1.0))
        bpm_stable = float(np.clip(bpm_stability_score, 0.0, 1.0))
        lighting = float(np.clip(illumination_stability, 0.0, 1.0))
        periodicity = float(np.clip(periodicity_score, 0.0, 1.0))
        harmonic = float(np.clip(harmonic_score / 1.2, 0.0, 1.0))

        usability = (
            0.24 * motion
            + 0.20 * roi
            + 0.18 * temporal
            + 0.16 * bpm_stable
            + 0.10 * lighting
            + 0.12 * periodicity
        )
        signal_strength = 0.5 * spectral + 0.3 * var_score + 0.2 * harmonic
        score = 0.58 * usability + 0.42 * signal_strength

        if motion >= 0.72 and roi >= 0.65 and periodicity >= 0.5 and bpm_stable >= 0.6:
            score = max(score, 0.72 + 0.16 * spectral)
        if motion < 0.45 or roi < 0.4:
            score *= 0.75

        return float(np.clip(score, 0.0, 1.0))
