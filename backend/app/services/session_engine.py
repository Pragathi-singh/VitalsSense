"""5-minute monitoring session engine — additive timeline collection."""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

SESSION_DURATION_SEC = 300


@dataclass
class SessionTimeline:
    session_id: str
    user_id: str
    started_at: float = field(default_factory=time.time)
    duration_limit_sec: int = SESSION_DURATION_SEC
    status: str = 'active'
    bpm: List[float] = field(default_factory=list)
    confidence: List[float] = field(default_factory=list)
    respiratory_rate: List[float] = field(default_factory=list)
    hrv_ms: List[float] = field(default_factory=list)
    stress_score: List[float] = field(default_factory=list)
    stress_state: List[str] = field(default_factory=list)
    perfusion: List[float] = field(default_factory=list)
    signal_quality: List[float] = field(default_factory=list)
    fft_confidence: List[float] = field(default_factory=list)
    fft_peak_bpm: List[float] = field(default_factory=list)
    motion_score: List[float] = field(default_factory=list)
    face_stability: List[float] = field(default_factory=list)
    illumination_stability: List[float] = field(default_factory=list)
    roi_coverage: List[float] = field(default_factory=list)
    waveform_samples: List[List[float]] = field(default_factory=list)
    timestamps_ms: List[float] = field(default_factory=list)
    frame_count: int = 0

    def remaining_seconds(self) -> int:
        elapsed = time.time() - self.started_at
        return max(0, int(self.duration_limit_sec - elapsed))

    def is_expired(self) -> bool:
        return self.remaining_seconds() <= 0

    def record(self, payload: Dict[str, Any]) -> None:
        if self.status != 'active':
            return
        debug = payload.get('debug') or {}
        ts = float(payload.get('capture_ts_ms') or time.time() * 1000.0)
        self.timestamps_ms.append(ts)
        self.frame_count += 1

        if payload.get('heart_rate') is not None and payload.get('valid_prediction'):
            self.bpm.append(float(payload['heart_rate']))
        conf = payload.get('confidence')
        if conf is not None:
            self.confidence.append(float(conf))

        rr = payload.get('respiratory_rate')
        if rr is not None and (payload.get('respiratory_valid') or debug.get('respiratory_valid')):
            self.respiratory_rate.append(float(rr))

        hrv = payload.get('hrv_ms')
        if hrv is not None and (payload.get('hrv_valid') or debug.get('hrv_valid')):
            self.hrv_ms.append(float(hrv))

        stress = payload.get('stress_score')
        if stress is not None:
            self.stress_score.append(float(stress))
        state = payload.get('stress_state') or debug.get('stress_state')
        if state:
            self.stress_state.append(str(state))

        perf = payload.get('perfusion_score') or debug.get('perfusion_score')
        if perf is not None:
            self.perfusion.append(float(perf))

        sq = payload.get('signal_quality')
        if sq is not None:
            self.signal_quality.append(float(sq))

        fft_c = debug.get('fft_confidence')
        if fft_c is not None:
            self.fft_confidence.append(float(fft_c))
        fft_b = debug.get('fft_peak_bpm')
        if fft_b is not None:
            self.fft_peak_bpm.append(float(fft_b))

        motion = debug.get('motion_score')
        if motion is not None:
            self.motion_score.append(float(motion))
        fs = debug.get('face_stability')
        if fs is not None:
            self.face_stability.append(float(fs))
        illum = debug.get('illumination_stability')
        if illum is not None:
            self.illumination_stability.append(float(illum))
        cov = debug.get('roi_coverage')
        if cov is not None:
            self.roi_coverage.append(float(cov))

        series = debug.get('normalized_signal') or debug.get('filtered_signal')
        if isinstance(series, list) and len(series) >= 4:
            self.waveform_samples.append([float(v) for v in series[-40:]])

    def freeze(self) -> Dict[str, Any]:
        self.status = 'completed'
        return self.to_metrics_dict()

    def to_metrics_dict(self) -> Dict[str, Any]:
        def stats(vals: List[float]) -> Dict[str, Optional[float]]:
            if not vals:
                return {'mean': None, 'std': None, 'min': None, 'max': None, 'count': 0}
            arr = np.asarray(vals, dtype=np.float64)
            return {
                'mean': float(np.mean(arr)),
                'std': float(np.std(arr)),
                'min': float(np.min(arr)),
                'max': float(np.max(arr)),
                'count': int(len(arr)),
            }

        fft_consistency = 0.0
        if len(self.fft_peak_bpm) >= 3 and len(self.bpm) >= 3:
            fft_arr = np.asarray(self.fft_peak_bpm[-20:], dtype=np.float64)
            bpm_arr = np.asarray(self.bpm[-20:], dtype=np.float64)
            if fft_arr.size and bpm_arr.size:
                err = float(np.mean(np.abs(fft_arr - bpm_arr[: fft_arr.size])))
                fft_consistency = float(np.clip(1.0 - err / 25.0, 0.0, 1.0))

        session_quality = 0.0
        if self.confidence:
            session_quality = float(np.clip(
                0.35 * np.mean(self.confidence)
                + 0.25 * (np.mean(self.signal_quality) if self.signal_quality else 0.0)
                + 0.20 * fft_consistency
                + 0.20 * (np.mean(self.motion_score) if self.motion_score else 0.5),
                0.0,
                1.0,
            ))

        return {
            'session_id': self.session_id,
            'user_id': self.user_id,
            'duration_limit_sec': self.duration_limit_sec,
            'elapsed_sec': round(time.time() - self.started_at, 1),
            'frame_count': self.frame_count,
            'status': self.status,
            'bpm': stats(self.bpm),
            'confidence': stats(self.confidence),
            'respiratory_rate': stats(self.respiratory_rate),
            'hrv_ms': stats(self.hrv_ms),
            'stress_score': stats(self.stress_score),
            'perfusion': stats(self.perfusion),
            'signal_quality': stats(self.signal_quality),
            'fft_confidence': stats(self.fft_confidence),
            'fft_peak_bpm': stats(self.fft_peak_bpm),
            'motion_score': stats(self.motion_score),
            'face_stability': stats(self.face_stability),
            'illumination_stability': stats(self.illumination_stability),
            'roi_coverage': stats(self.roi_coverage),
            'fft_consistency': fft_consistency,
            'session_quality': session_quality,
            'timestamps_ms': self.timestamps_ms[-500:],
            'bpm_series': self.bpm[-200:],
            'respiratory_series': self.respiratory_rate[-200:],
            'hrv_series': self.hrv_ms[-200:],
            'confidence_series': self.confidence[-200:],
            'motion_series': self.motion_score[-200:],
            'stress_states': self.stress_state[-50:],
            'waveform_samples': self.waveform_samples[-20:],
        }


class SessionEngine:
    """In-memory 5-minute session timeline collector (parallel to inference buffers)."""

    _instance: Optional['SessionEngine'] = None
    _timelines: Dict[str, SessionTimeline]

    def __init__(self) -> None:
        self._timelines = {}

    @classmethod
    def get_instance(cls) -> 'SessionEngine':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def register(self, session_id: str, user_id: str) -> SessionTimeline:
        tl = SessionTimeline(session_id=session_id, user_id=user_id)
        self._timelines[session_id] = tl
        return tl

    def get(self, session_id: str) -> Optional[SessionTimeline]:
        return self._timelines.get(session_id)

    def record_frame(self, session_id: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        tl = self._timelines.get(session_id)
        if tl is None:
            return None
        tl.record(payload)
        return {
            'remaining_seconds': tl.remaining_seconds(),
            'duration_limit_sec': tl.duration_limit_sec,
            'session_status': tl.status,
            'frame_count': tl.frame_count,
        }

    def finalize(self, session_id: str) -> Optional[Dict[str, Any]]:
        tl = self._timelines.get(session_id)
        if tl is None:
            return None
        metrics = tl.freeze()
        del self._timelines[session_id]
        return metrics

    def live_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        tl = self._timelines.get(session_id)
        if tl is None:
            return None
        return {
            'remaining_seconds': tl.remaining_seconds(),
            'duration_limit_sec': tl.duration_limit_sec,
            'session_status': tl.status,
            'frame_count': tl.frame_count,
            'metrics_preview': tl.to_metrics_dict(),
        }
