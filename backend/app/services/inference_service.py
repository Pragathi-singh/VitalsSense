"""Inference service with persistent session-level buffering"""
import os
import sys
import time
import cv2
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, Optional
from collections import defaultdict
from matplotlib import pyplot as plt

from src.inference.inference_engine import _roi_vector_from_debug_means

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.inference.inference_engine import InferenceEngine
from src.logger import get_logger
from backend.app.services.frame_profiler import FrameProfiler
from backend.app.services.bpm_smoother import SessionBpmSmoother
from backend.app.services.roi_smoother import RoiTemporalSmoother
from backend.app.services.fft_tracker import SessionFftTracker
from backend.app.services.vitals_smoother import SessionVitalsSmoother

logger = get_logger(__name__)
SESSION_BUFFER_MIN_FRAMES = 60
LIVE_DEBUG_SAVE = os.getenv('VITALSENSE_DEBUG', '0') == '1'
LIVE_VERBOSE = os.getenv('VITALSENSE_VERBOSE', '0') == '1'
SIGNAL_PREVIEW_INTERVAL = 10
ML_PREDICT_INTERVAL = int(os.getenv('VITALSENSE_ML_INTERVAL', '5'))
FFT_UPDATE_INTERVAL = int(os.getenv('VITALSENSE_FFT_INTERVAL', '10'))


class SessionFrameBuffer:
    """Persistent frame buffer per session"""
    def __init__(self, max_size: int = 300):
        self.max_size = max_size
        self.frames = []  # List of roi_means (9-dim BGR vectors)
        self.timestamps = []
        self.wall_times = []
        self.client_capture_times = []
        self.face_boxes = []  # List of face bounding boxes
        self.last_ml_result: Optional[Dict] = None
        self.illuminations = []  # Mean illumination per frame
        self.face_areas = []
        self.roi_areas = []
        self.last_face_detected = False
        self.last_roi_valid = False
        self.last_face_method = 'none'
        
    def add(
        self,
        roi_means: np.ndarray,
        face_box: Optional[np.ndarray] = None,
        illumination: float = 0.0,
        roi_area: float = 0.0,
        face_area: float = 0.0,
        session_id: Optional[str] = None,
        client_ts_ms: Optional[float] = None,
    ) -> int:
        """Add frame to buffer, return current buffer size"""
        if roi_means is not None:
            self.frames.append(roi_means)
            if roi_means.ndim != 1 or roi_means.shape[0] != 9:
                logger.warning(
                    f"BUFFER_APPEND_INVALID_ROI session={session_id or 'unknown'} "
                    f"shape={getattr(roi_means, 'shape', None)} values={roi_means}"
                )
            self.timestamps.append(len(self.frames))
            self.wall_times.append(time.time())
            if client_ts_ms is not None:
                self.client_capture_times.append(float(client_ts_ms) / 1000.0)
            self.face_boxes.append(face_box if face_box is not None else None)
            self.illuminations.append(float(illumination))
            self.roi_areas.append(float(roi_area))
            self.face_areas.append(float(face_area))
            if len(self.frames) > self.max_size:
                self.frames.pop(0)
                self.timestamps.pop(0)
                self.wall_times.pop(0)
                if self.client_capture_times:
                    self.client_capture_times.pop(0)
                self.face_boxes.pop(0)
                self.illuminations.pop(0)
                self.roi_areas.pop(0)
                self.face_areas.pop(0)
                logger.info(f"BUFFER_DISCARD session={session_id or 'unknown'} max_size={self.max_size}")
        return len(self.frames)

    def get_effective_fps(self, default_fps: float = 5.0) -> Tuple[float, float]:
        """Estimate capture FPS from client capture timestamps (preferred) or server receive times."""
        times = self.client_capture_times if len(self.client_capture_times) >= 2 else self.wall_times
        if len(times) < 2:
            return float(default_fps), float(1000.0 / max(default_fps, 1.0))
        deltas = np.diff(np.asarray(times[-min(len(times), 40):], dtype=np.float64))
        deltas = deltas[(deltas > 1e-3) & (deltas < 3.0)]
        if deltas.size == 0:
            return float(default_fps), float(1000.0 / max(default_fps, 1.0))
        mean_delta = float(np.median(deltas))
        fps = float(1.0 / mean_delta)
        fps = float(np.clip(fps, 4.0, 30.0))
        return fps, mean_delta * 1000.0

    def get_face_stability(self) -> float:
        """Estimate face/ROI stability from bounding box motion."""
        if len(self.face_boxes) < 2:
            return 1.0
        valid_boxes = [b for b in self.face_boxes if b is not None]
        if len(valid_boxes) < 2:
            return 0.0
        displacements = []
        for prev, curr in zip(valid_boxes[:-1], valid_boxes[1:]):
            dx = abs(curr[0] - prev[0])
            dy = abs(curr[1] - prev[1])
            size = max(1.0, min(prev[2], prev[3], curr[2], curr[3]))
            displacements.append((dx + dy) / size)
        mean_disp = float(np.mean(displacements)) if displacements else 0.0
        stability = float(np.clip(1.0 - mean_disp, 0.0, 1.0))
        return stability

    def get_illumination_stability(self) -> float:
        """Estimate illumination stability from consecutive frame brightness."""
        if len(self.illuminations) < 3:
            return 1.0
        values = np.asarray(self.illuminations, dtype=np.float32)
        mean_val = float(np.mean(values))
        if mean_val <= 0.0:
            return 0.0
        stability = 1.0 - float(np.std(values) / (mean_val + 1e-8))
        return float(np.clip(stability, 0.0, 1.0))

    def get_roi_coverage(self) -> float:
        """Estimate ROI coverage relative to detected face area."""
        if not self.face_areas or not self.roi_areas:
            return 0.0
        avg_face = float(np.mean(self.face_areas))
        avg_roi = float(np.mean(self.roi_areas))
        if avg_face <= 0:
            return 0.0
        return float(np.clip(avg_roi / avg_face, 0.0, 1.0))
    
    def get_buffer(self) -> Optional[np.ndarray]:
        """Get current buffer as array, or None if insufficient frames"""
        if len(self.frames) < SESSION_BUFFER_MIN_FRAMES:
            return None
        return np.array(self.frames, dtype=np.float32)

    def is_ready(self) -> bool:
        """Check if buffer has sufficient frames for inference"""
        return len(self.frames) >= SESSION_BUFFER_MIN_FRAMES
    
    def get_fill_level(self) -> float:
        """Return fill level as 0-1 (0=empty, 1=full)"""
        return min(1.0, len(self.frames) / float(SESSION_BUFFER_MIN_FRAMES))
class InferenceService:
    """Service for model inference with persistent session buffering"""
    
    _instance = None
    _model = None
    
    @classmethod
    def get_instance(cls):
        """Singleton pattern"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def __init__(self):
        self.inference_engine = None
        self.model_path = None
        self.session_buffers: Dict[str, SessionFrameBuffer] = defaultdict(lambda: SessionFrameBuffer(max_size=300))
        self.session_smoothers: Dict[str, SessionBpmSmoother] = defaultdict(SessionBpmSmoother)
        self.session_roi_smoothers: Dict[str, RoiTemporalSmoother] = defaultdict(RoiTemporalSmoother)
        self.session_fft_trackers: Dict[str, SessionFftTracker] = defaultdict(SessionFftTracker)
        self.session_vitals_smoothers: Dict[str, SessionVitalsSmoother] = defaultdict(SessionVitalsSmoother)
    
    def load_model(self, model_path: str):
        """Load model"""
        self.model_path = model_path
        try:
            self.inference_engine = InferenceEngine(model_path)
        except Exception as e:
            # Keep model reference None on failure but surface error to caller
            self.inference_engine = None
            raise

    def is_ready(self) -> bool:
        """Return True when inference engine is initialized and ready."""
        return self.inference_engine is not None
    
    def _attempt_lazy_load(self):
        if self.inference_engine is not None:
            return
        if self.model_path is not None:
            try:
                self.load_model(self.model_path)
                return
            except Exception:
                pass

        # Check several common default model locations
        project_root = Path(__file__).resolve().parents[3]
        candidates = [
            project_root / "models" / "final_model.pt",
            project_root / "models" / "best_model.keras",
            project_root / "optimized_model" / "rppg_optimized_torchscript.pt",
            project_root / "models" / "best_model.pt",
        ]

        for p in candidates:
            if p.exists():
                try:
                    self.load_model(str(p))
                    return
                except Exception:
                    continue
    
    def predict(
        self,
        frame: np.ndarray,
        session_id: Optional[str] = None,
        frame_index: int = 0,
        client_ts_ms: Optional[float] = None,
    ) -> Dict:
        """
        Predict vitals from a single camera frame with session-level buffering.
        Returns a dict with multi-vitals and metadata.
        """
        profiler = FrameProfiler(session_id=session_id, frame_index=frame_index)
        if self.inference_engine is None:
            self._attempt_lazy_load()
        if self.inference_engine is None:
            raise ValueError("Model not loaded")

        roi_means, extraction_debug = self.inference_engine._extract_mean_rgb_features_for_buffering(
            frame,
            session_id=session_id,
            frame_index=frame_index,
        )
        profiler.mark('face_roi_rgb_ms')
        debug = extraction_debug or {}
        face_detected = bool(debug.get('face_detected', False))
        roi_valid = bool(debug.get('roi_valid', False))
        face_method = debug.get('face_method', 'none')

        if roi_means is None and roi_valid:
            roi_means = _roi_vector_from_debug_means(debug.get('roi_means', {}))
            if roi_means is not None:
                debug['roi_vector'] = roi_means.tolist()
                if LIVE_VERBOSE:
                    logger.info('RGB_DEBUG session=%s frame=%s service_synth', session_id, frame_index)

        debug['required_buffer_size'] = SESSION_BUFFER_MIN_FRAMES
        debug['buffer_size'] = 0
        debug['face_detected'] = face_detected
        debug['roi_valid'] = roi_valid
        
        # Accumulate in session buffer if session_id provided
        buffer_fill = 0.0
        buffer_ready = False
        bpm = None
        confidence = 0.0
        extra = {}
        engine_prediction_valid = False
        metadata_inf: Dict = {}
        merged_debug: Dict = {}
        metadata = {
            'face_detected': face_detected,
            'window_complete': False,
            'valid_prediction': False,
            'buffer_fill': 0.0,
        }
        
        if session_id:
            buffer = self.session_buffers[session_id]
            buffer.last_face_detected = face_detected or buffer.last_face_detected
            buffer.last_roi_valid = roi_valid or buffer.last_roi_valid
            buffer.last_face_method = face_method if face_detected else buffer.last_face_method

            if roi_means is not None:
                roi_smoother = self.session_roi_smoothers[session_id]
                roi_means, roi_stable = roi_smoother.smooth_vector(roi_means)
                motion_metrics = roi_smoother.update_box(
                    np.array(debug['face_box'], dtype=np.int32) if debug.get('face_box') is not None else None
                )
                sharpness = float(debug.get('frame_sharpness', 0.0))
                sharp_ok = bool(debug.get('frame_sharpness_ok', sharpness >= 45.0))
                head_disp = float(motion_metrics.get('head_displacement', 0.0))
                roi_drift = float(motion_metrics.get('roi_drift', 0.0))
                motion_penalty = float(np.clip(head_disp * 2.5 + roi_drift * 1.5, 0.0, 0.7))
                if not sharp_ok:
                    motion_penalty = min(1.0, motion_penalty + 0.25)
                motion_score = float(np.clip(1.0 - motion_penalty, 0.2, 1.0))
                debug['motion_score'] = motion_score
                debug['roi_stable'] = roi_stable
                debug.update(motion_metrics)
                if LIVE_VERBOSE or frame_index % 20 == 0:
                    logger.info(
                        'MOTION_DEBUG head_displacement=%.4f roi_drift=%.4f frame_sharpness=%.1f motion_score=%.3f',
                        head_disp,
                        roi_drift,
                        sharpness,
                        motion_score,
                    )
                buffer.add(
                    roi_means,
                    face_box=np.array(debug['face_box'], dtype=np.int32) if debug.get('face_box') is not None else None,
                    illumination=float(debug.get('illumination_mean', 0.0)),
                    roi_area=float(debug.get('roi_area', 0.0)),
                    face_area=float(debug.get('face_area', 0.0)),
                    session_id=session_id,
                    client_ts_ms=client_ts_ms,
                )
            profiler.mark('buffer_append_ms')

            buffer_fill = buffer.get_fill_level()
            buffer_ready = buffer.is_ready()
            current_buffer_size = len(buffer.frames)
            metadata['buffer_fill'] = buffer_fill

            effective_fps, mean_delta_ms = buffer.get_effective_fps(default_fps=5.0)
            if len(buffer.wall_times) >= 2 or len(buffer.client_capture_times) >= 2:
                self.inference_engine.set_sampling_fps(effective_fps)

            partial_window = np.asarray(buffer.frames, dtype=np.float32) if buffer.frames else None
            run_fft = buffer_ready and (frame_index % FFT_UPDATE_INTERVAL == 0)
            include_series = buffer_ready and (frame_index % FFT_UPDATE_INTERVAL == 0)
            fft_tracker = self.session_fft_trackers[session_id]
            ml_hint = (buffer.last_ml_result or {}).get('bpm')
            if run_fft or frame_index % SIGNAL_PREVIEW_INTERVAL == 0:
                signal_diag = self.inference_engine.compute_buffer_signal_diagnostics(
                    partial_window,
                    run_fft=run_fft,
                    include_series=include_series,
                    fft_tracker=fft_tracker,
                    ml_hint_bpm=ml_hint,
                )
            else:
                quick_var = 0.0
                if partial_window is not None and len(partial_window) >= 3:
                    green = partial_window[:, [1, 4, 7]].mean(axis=1)
                    quick_var = float(np.var(green))
                signal_diag = {
                    'signal_length': len(buffer.frames),
                    'signal_variance': quick_var,
                    'signal_valid': quick_var > 1e-6,
                    'fft_active': bool(buffer.last_ml_result and buffer.last_ml_result.get('fft_active')),
                    'fft_peak_bpm': (buffer.last_ml_result or {}).get('fft_peak_bpm', 0.0),
                    'fft_confidence': (buffer.last_ml_result or {}).get('fft_confidence', 0.0),
                }
            profiler.mark('signal_fft_ms')
            debug.update({
                'buffer_fill': buffer_fill,
                'buffer_ready': buffer_ready,
                'buffer_size': current_buffer_size,
                'effective_fps': effective_fps,
                'mean_delta_ms': mean_delta_ms,
                'capture_fps_hint': effective_fps,
                'face_stability': buffer.get_face_stability(),
                'illumination_stability': buffer.get_illumination_stability(),
                'roi_coverage': buffer.get_roi_coverage(),
                'face_detected': face_detected or buffer.last_face_detected,
                'roi_valid': roi_valid or buffer.last_roi_valid,
                'face_method': face_method if face_detected else buffer.last_face_method,
            })
            debug.update(signal_diag)

            should_run_ml = buffer_ready and (
                frame_index % ML_PREDICT_INTERVAL == 0 or buffer.last_ml_result is None
            )
            if should_run_ml:
                window_array = buffer.get_buffer()
                if window_array is not None:
                    motion_score = float(debug.get('motion_score', 1.0))
                    fft_tracker = self.session_fft_trackers[session_id]
                    bpm, confidence, metadata_inf, extra = self.inference_engine._predict_from_window(
                        window_array,
                        face_stability=buffer.get_face_stability(),
                        illumination_stability=buffer.get_illumination_stability(),
                        motion_score=motion_score,
                        roi_coverage=buffer.get_roi_coverage(),
                        fft_tracker=fft_tracker,
                    )
                    if bpm is not None:
                        fft_tracker.set_reference(bpm)
                    profiler.mark('model_inference_ms')
                    engine_prediction_valid = bool(
                        metadata_inf.get('valid_prediction', False) and bpm is not None
                    )
                    merged_debug = {**debug, **(extra.get('debug') or {})}
                    buffer.last_ml_result = {
                        'bpm': bpm,
                        'confidence': confidence,
                        'extra': extra,
                        'metadata_inf': metadata_inf,
                        'engine_prediction_valid': engine_prediction_valid,
                        'merged_debug': merged_debug,
                    }
            elif buffer_ready and buffer.last_ml_result:
                cached = buffer.last_ml_result
                bpm = cached.get('bpm')
                confidence = float(cached.get('confidence') or 0.0)
                metadata_inf = cached.get('metadata_inf') or {}
                extra = cached.get('extra') or {'debug': debug}
                engine_prediction_valid = bool(cached.get('engine_prediction_valid'))
                merged_debug = {**debug, **(extra.get('debug') or {})}
            else:
                merged_debug = debug
                extra = {'debug': debug}

            if buffer_ready:
                merged_debug['face_detected'] = bool(
                    face_detected or buffer.last_face_detected or merged_debug.get('face_detected', False)
                )
                merged_debug['roi_valid'] = bool(
                    roi_valid or buffer.last_roi_valid or merged_debug.get('roi_valid', False)
                )
                merged_debug['buffer_ready'] = True
                merged_debug['buffer_size'] = current_buffer_size
                merged_debug['buffer_fill'] = buffer_fill
                merged_debug['effective_fps'] = effective_fps
                merged_debug['mean_delta_ms'] = mean_delta_ms
                extra['debug'] = merged_debug
                if LIVE_DEBUG_SAVE and session_id:
                    self._save_debug_snapshot(frame, extra['debug'], session_id, frame_index, save_always=True)
                if bpm is not None:
                    metadata['window_complete'] = True
                    metadata['valid_prediction'] = engine_prediction_valid
                    metadata.update(metadata_inf if isinstance(metadata_inf, dict) else {})
                if confidence <= 0.0 and extra.get('confidence'):
                    confidence = float(extra.get('confidence', 0.0))
            else:
                extra['debug'] = debug
        elif roi_means is not None:
            # No session buffering - single frame inference (for compatibility)
            logger.info(f"SINGLE_FRAME_INFERENCE session={session_id}")
            bpm, confidence, metadata, extra = self.inference_engine.predict_bpm(frame)
            if extra.get('debug'):
                extra['debug'] = {**debug, **extra['debug']}
            else:
                extra['debug'] = debug
        else:
            extra['debug'] = debug

        if session_id and session_id in self.session_buffers:
            buffer = self.session_buffers[session_id]
            debug['face_detected'] = bool(debug.get('face_detected', False) or buffer.last_face_detected)
            debug['roi_valid'] = bool(debug.get('roi_valid', False) or buffer.last_roi_valid)

        metadata['face_detected'] = bool(debug.get('face_detected', False))

        validated_bpm = self._validate_bpm(bpm)
        if validated_bpm is not None:
            validated_bpm = int(round(validated_bpm))
        validated_quality = self._validate_quality(extra.get('signal_quality', 0.0))

        if session_id and session_id in self.session_buffers:
            buffer = self.session_buffers[session_id]
            window_for_vitals = buffer.get_buffer()
            if window_for_vitals is None and buffer.frames:
                window_for_vitals = np.asarray(buffer.frames, dtype=np.float32)
            if (
                buffer.is_ready()
                and window_for_vitals is not None
                and len(window_for_vitals) >= 20
                and validated_bpm is not None
            ):
                self.inference_engine.record_bpm_for_hrv(validated_bpm)
                live_vitals = self.inference_engine.compute_session_vitals(
                    window_for_vitals,
                    heart_rate=float(validated_bpm),
                    confidence=float(confidence),
                    quality=float(validated_quality or debug.get('signal_quality', 0.3)),
                    motion_score=float(debug.get('motion_score', 1.0)),
                    face_stability=buffer.get_face_stability(),
                    roi_coverage=buffer.get_roi_coverage(),
                    illumination_stability=buffer.get_illumination_stability(),
                    fft_confidence=float(debug.get('fft_confidence', 0.0)),
                )
                if live_vitals:
                    extra.update(live_vitals)

        debug_payload = extra.get('debug', debug)

        # Emit a concise validation log just before computing rejection reason
        signal_variance = float(debug_payload.get('signal_variance', 0.0) or 0.0)
        signal_valid = bool(debug_payload.get('signal_valid', signal_variance > 1e-6))
        if LIVE_VERBOSE:
            logger.info(
                'VALIDATION_DEBUG session=%s frame=%s face_detected=%s roi_valid=%s buffer_ready=%s '
                'signal_valid=%s variance=%.6f fft_conf=%.3f quality=%.3f confidence=%.3f',
                session_id or 'nosession',
                frame_index,
                metadata['face_detected'],
                bool(debug_payload.get('roi_valid', False)),
                bool(debug_payload.get('buffer_ready', False)),
                signal_valid,
                signal_variance,
                float(debug_payload.get('fft_confidence', 0.0) or 0.0),
                validated_quality,
                float(confidence),
            )
        service_reason = self._determine_rejection_reason(
            face_detected=metadata['face_detected'],
            roi_valid=bool(debug_payload.get('roi_valid', False)),
            buffer_ready=bool(debug_payload.get('buffer_ready', False)),
            bpm=validated_bpm,
            quality=validated_quality,
            confidence=confidence,
            face_stability=debug_payload.get('face_stability', 1.0),
            illumination_stability=debug_payload.get('illumination_stability', 1.0),
            fft_confidence=debug_payload.get('fft_confidence', 0.0),
            signal_variance=signal_variance,
            motion_score=debug_payload.get('motion_score'),
            frame_sharpness_ok=bool(debug_payload.get('frame_sharpness_ok', True)),
        )
        engine_status = debug_payload.get('validation_status') or debug_payload.get('rejection_reason')
        if engine_prediction_valid and validated_bpm is not None:
            debug_payload['rejection_reason'] = 'Signal accepted'
            debug_payload['bpm_source'] = debug_payload.get('bpm_source', 'ml')
        elif engine_status and engine_status not in ('Signal accepted',):
            debug_payload['rejection_reason'] = engine_status
        else:
            debug_payload['rejection_reason'] = service_reason
        debug_payload['signal_valid'] = signal_valid
        debug_payload['ml_bpm'] = debug_payload.get('ml_bpm')
        debug_payload = self._serialize_debug_payload(debug_payload)

        if LIVE_VERBOSE or frame_index % 30 == 0:
            logger.info(
                'VALIDATION_GATE_DEBUG session=%s engine_valid=%s service_reason=%s final_reason=%s '
                'ml_bpm=%s validated_bpm=%s conf=%.3f',
                session_id or 'nosession',
                engine_prediction_valid,
                service_reason,
                debug_payload.get('rejection_reason'),
                debug_payload.get('ml_bpm'),
                validated_bpm,
                float(confidence),
            )

        final_valid_prediction = bool(
            validated_bpm is not None
            and (
                engine_prediction_valid
                or debug_payload.get('rejection_reason') == 'Signal accepted'
            )
        )

        if session_id:
            smoother = self.session_smoothers[session_id]
            motion_score = float(debug_payload.get('motion_score', 1.0))
            dt_sec = float(debug_payload.get('mean_delta_ms', 200.0) or 200.0) / 1000.0
            display_bpm, display_conf, display_valid, hold_note, stability_debug = smoother.apply(
                bpm=validated_bpm,
                confidence=float(confidence),
                ml_bpm=debug_payload.get('ml_bpm'),
                valid_now=final_valid_prediction,
                signal_valid=signal_valid,
                motion_score=motion_score,
                dt_sec=dt_sec,
                fft_bpm=debug_payload.get('fft_peak_bpm') or debug_payload.get('fft_bpm'),
            )
            debug_payload['bpm_stability'] = stability_debug
            stab_score = float(stability_debug.get('stability_score', 0.5))
            if display_valid and stab_score >= 0.65:
                display_conf = float(np.clip(display_conf + 0.08 * stab_score, 0.0, 0.95))
            debug_payload['ux_status'] = {
                'signal_stable': stab_score >= 0.65 and signal_valid,
                'low_motion': motion_score >= 0.72,
                'good_lighting': float(debug_payload.get('illumination_stability', 0.0)) >= 0.6,
            }
            debug_payload['stability_score'] = stab_score
            if display_valid and display_bpm is not None:
                validated_bpm = int(round(display_bpm))
                confidence = display_conf
                final_valid_prediction = True
                debug_payload['bpm_hold_note'] = hold_note
            metadata['valid_prediction'] = final_valid_prediction
        else:
            metadata['valid_prediction'] = final_valid_prediction

        profiler.mark('validation_ms')
        profiler.log_summary()

        if session_id and frame_index % 25 == 0:
            logger.info(
                'FPS_DEBUG session=%s capture_fps=%.2f effective_fps=%s dropped=n/a queue=0',
                session_id,
                float(debug_payload.get('effective_fps', 0.0)),
                debug_payload.get('effective_fps'),
            )

        if LIVE_VERBOSE or frame_index % 30 == 0:
            logger.info(
                'FINAL_RESPONSE_DEBUG session=%s valid=%s heart_rate=%s confidence=%.3f '
                'ml_bpm=%s fft_bpm=%s reason=%s total_ms=%.1f',
                session_id or 'nosession',
                final_valid_prediction,
                validated_bpm,
                float(confidence),
                debug_payload.get('ml_bpm'),
                debug_payload.get('fft_peak_bpm'),
                debug_payload.get('rejection_reason'),
                profiler.total_ms(),
            )

        display_confidence_pct = int(round(float(np.clip(confidence, 0.0, 1.0)) * 100))
        display_quality_pct = int(round(float(np.clip(validated_quality, 0.0, 1.0)) * 100))
        debug_payload['confidence_percent'] = display_confidence_pct
        debug_payload['signal_quality_percent'] = display_quality_pct

        vitals_payload = {
            'respiratory': {
                'respiratory_rate': extra.get('respiratory_rate'),
                'respiratory_valid': extra.get('respiratory_valid', False),
                'respiratory_confidence': extra.get('respiratory_confidence', 0.0),
                'respiratory_quality': extra.get('respiratory_quality', 0.0),
                'respiratory_trend': extra.get('respiratory_trend', 'insufficient'),
            },
            'hrv': {
                'hrv_ms': extra.get('hrv_ms'),
                'hrv_valid': extra.get('hrv_valid', False),
                'sdnn_ms': extra.get('sdnn_ms'),
                'rmssd_ms': extra.get('rmssd_ms'),
                'hrv_trend': extra.get('hrv_trend', 'insufficient'),
            },
            'perfusion': {
                'perfusion_score': extra.get('perfusion_score'),
                'perfusion_valid': extra.get('perfusion_valid', False),
                'perfusion_percent': extra.get('perfusion_percent', 0),
                'perfusion_trend': extra.get('perfusion_trend', 'insufficient'),
            },
            'stress': {
                'stress_state': extra.get('stress_state', 'Insufficient signal'),
                'stress_score': extra.get('stress_score'),
                'stress_valid': extra.get('stress_valid', False),
                'stress_trend': extra.get('stress_trend', 'insufficient'),
            },
        }
        if session_id:
            vitals_smoother = self.session_vitals_smoothers[session_id]
            smoothed_vitals = vitals_smoother.apply(
                respiratory=vitals_payload['respiratory'],
                hrv=vitals_payload['hrv'],
                perfusion=vitals_payload['perfusion'],
                stress=vitals_payload['stress'],
                signal_valid=bool(signal_valid),
                hr_valid=bool(final_valid_prediction and validated_bpm is not None),
            )
            debug_payload.update(smoothed_vitals)
        else:
            debug_payload.update({
                'respiratory_rate': extra.get('respiratory_rate'),
                'respiratory_valid': extra.get('respiratory_valid', False),
                'stress_state': extra.get('stress_state', 'Insufficient signal'),
                'perfusion_percent': extra.get('perfusion_percent', 0),
            })

        rr_out = debug_payload.get('respiratory_rate')
        hrv_out = debug_payload.get('hrv_ms')
        stress_out = debug_payload.get('stress_score')
        perf_out = debug_payload.get('perfusion_score')

        result = {
            'heart_rate': validated_bpm,
            'respiratory_rate': rr_out if debug_payload.get('respiratory_valid') else None,
            'respiratory_valid': bool(debug_payload.get('respiratory_valid', False)),
            'respiratory_confidence': float(debug_payload.get('respiratory_confidence', 0.0)),
            'respiratory_quality': float(debug_payload.get('respiratory_quality', 0.0)),
            'respiratory_trend': debug_payload.get('respiratory_trend', 'insufficient'),
            'hrv_ms': hrv_out if debug_payload.get('hrv_valid') else None,
            'hrv_valid': bool(debug_payload.get('hrv_valid', False)),
            'sdnn_ms': debug_payload.get('sdnn_ms'),
            'rmssd_ms': debug_payload.get('rmssd_ms'),
            'hrv_trend': debug_payload.get('hrv_trend', 'insufficient'),
            'stress_score': float(stress_out) if stress_out is not None and debug_payload.get('stress_valid') else None,
            'stress_state': debug_payload.get('stress_state', 'Insufficient signal'),
            'stress_valid': bool(debug_payload.get('stress_valid', False)),
            'stress_trend': debug_payload.get('stress_trend', 'insufficient'),
            'perfusion_score': perf_out if debug_payload.get('perfusion_valid') else None,
            'perfusion_valid': bool(debug_payload.get('perfusion_valid', False)),
            'perfusion_percent': int(debug_payload.get('perfusion_percent', 0)),
            'perfusion_trend': debug_payload.get('perfusion_trend', 'insufficient'),
            'signal_quality': validated_quality,
            'signal_quality_percent': display_quality_pct,
            'confidence_percent': display_confidence_pct,
            'health_score': float(np.clip(extra.get('health_score', 0.0), 0.0, 1.0)),
            'confidence': float(np.clip(confidence, 0.0, 1.0)),
            'ai_insight': extra.get('ai_insight', None),
            'face_detected': metadata.get('face_detected', False),
            'window_complete': metadata.get('window_complete', False),
            'valid_prediction': final_valid_prediction,
            'buffer_fill': metadata.get('buffer_fill', 0.0),
            'debug': debug_payload,
        }

        # Save rejection snapshots for invalid predictions in debug mode
        if session_id and not result['valid_prediction'] and LIVE_DEBUG_SAVE:
            self._save_debug_snapshot(frame, debug_payload, session_id, frame_index)

        if session_id and LIVE_VERBOSE and frame_index % 30 == 0:
            logger.info(
                'Session %s: face=%s buffer=%.2f%% ready=%s bpm=%s reason=%s',
                session_id,
                metadata['face_detected'],
                buffer_fill * 100.0,
                buffer_ready,
                validated_bpm,
                debug_payload.get('rejection_reason'),
            )

        return result
    
    def _validate_bpm(self, bpm: Optional[float]) -> Optional[float]:
        """Validate BPM is in physiological range"""
        if bpm is None or bpm < 30.0 or bpm > 220.0:
            return None
        return float(bpm)
    
    def _validate_quality(self, quality: float) -> float:
        """Validate signal quality score"""
        return float(np.clip(quality, 0.0, 1.0))
    
    def clear_session_buffer(self, session_id: str):
        """Clear buffer for a session (e.g., on session end)"""
        if session_id in self.session_buffers:
            del self.session_buffers[session_id]
            logger.info(f"Cleared buffer for session {session_id}")
    
    def _determine_rejection_reason(
        self,
        face_detected: bool,
        roi_valid: bool,
        buffer_ready: bool,
        bpm: Optional[float],
        quality: float,
        confidence: float,
        face_stability: float,
        illumination_stability: float,
        fft_confidence: float,
        signal_variance: float = 0.0,
        motion_score: Optional[float] = None,
        frame_sharpness_ok: bool = True,
    ) -> str:
        if not face_detected:
            return "No face detected"
        if not roi_valid:
            return "ROI extraction failed"
        if not buffer_ready:
            return "Insufficient frames"
        if signal_variance <= 1e-6:
            return "Insufficient signal variance"
        if illumination_stability < 0.45:
            return "Low illumination"
        if face_stability < 0.45:
            return "ROI unstable"
        if not frame_sharpness_ok:
            return "Frame too blurry"
        if motion_score is not None and motion_score < 0.35:
            return "Excessive head movement"
        if bpm is None:
            return "Invalid physiological range"
        if quality < 0.2:
            return "Low signal quality"
        if confidence < 0.25:
            return "Low confidence"
        if fft_confidence < 0.3:
            return "No dominant pulse frequency"
        return "Signal accepted"

    def _save_debug_snapshot(
        self,
        frame: np.ndarray,
        debug_payload: Dict,
        session_id: str,
        frame_index: int = 0,
        save_always: bool = False,
    ):
        try:
            timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
            debug_root = Path('debug_output') / session_id / f"frame_{frame_index:04d}_{timestamp}"
            debug_root.mkdir(parents=True, exist_ok=True)
            debug_frame_path = debug_root / 'frame.jpg'
            cv2.imwrite(str(debug_frame_path), frame)

            for region in ['forehead', 'left_cheek', 'right_cheek']:
                box = debug_payload.get(f'{region}_box')
                if box is not None and len(box) == 4:
                    x, y, w, h = map(int, box)
                    roi = frame[y:y + h, x:x + w]
                    if roi is not None and roi.size > 0:
                        cv2.imwrite(str(debug_root / f'{region}.jpg'), roi)

            self._render_waveform_snapshot(debug_payload, debug_root / 'waveform.png')
            self._render_fft_snapshot(debug_payload, debug_root / 'fft.png')

            with open(debug_root / 'debug.json', 'w') as f:
                json.dump(self._serialize_debug_payload(debug_payload), f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save debug snapshot: {e}")
            return

    def _render_waveform_snapshot(self, debug_payload: Dict, output_path: Path):
        raw = np.asarray(debug_payload.get('raw_signal', []), dtype=np.float32)
        filtered = np.asarray(debug_payload.get('filtered_signal', []), dtype=np.float32)
        normalized = np.asarray(debug_payload.get('normalized_signal', []), dtype=np.float32)
        if raw.size == 0 and filtered.size == 0:
            return
        try:
            plt.figure(figsize=(6, 3))
            if raw.size > 0:
                plt.plot(raw, label='Raw Green', color='#38bdf8', alpha=0.8)
            if filtered.size > 0:
                plt.plot(filtered, label='Filtered', color='#22c55e', alpha=0.8)
            if normalized.size > 0:
                plt.plot(normalized, label='Normalized', color='#f97316', alpha=0.7)
            plt.title('PPG Waveform')
            plt.xlabel('Frame')
            plt.ylabel('Signal')
            plt.legend(loc='upper right', fontsize='small')
            plt.grid(True, alpha=0.2)
            plt.tight_layout()
            plt.savefig(str(output_path), dpi=120)
            plt.close()
        except Exception as e:
            logger.error(f"Failed to render waveform snapshot: {e}")

    def _render_fft_snapshot(self, debug_payload: Dict, output_path: Path):
        freqs = np.asarray(debug_payload.get('fft_freqs', []), dtype=np.float32)
        mags = np.asarray(debug_payload.get('fft_mags', []), dtype=np.float32)
        if freqs.size == 0 or mags.size == 0:
            return
        try:
            plt.figure(figsize=(6, 3))
            plt.plot(freqs, mags, color='#818cf8', linewidth=1.5)
            plt.fill_between(freqs, mags, color='#818cf8', alpha=0.2)
            plt.axvspan(0.8, 3.5, color='#34d399', alpha=0.12)
            plt.title('FFT Spectrum')
            plt.xlabel('Frequency (Hz)')
            plt.ylabel('Magnitude')
            plt.grid(True, alpha=0.2)
            peak = float(debug_payload.get('fft_peak_hz', 0.0))
            if peak > 0:
                plt.axvline(peak, color='#f97316', linestyle='--', linewidth=1.5)
                plt.text(peak, max(mags) * 0.8, 'Peak', color='#f97316', fontsize=9, rotation=90, verticalalignment='center')
            plt.tight_layout()
            plt.savefig(str(output_path), dpi=120)
            plt.close()
        except Exception as e:
            logger.error(f"Failed to render FFT snapshot: {e}")

    def _serialize_debug_payload(self, payload: Dict) -> Dict:
        def normalize(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, (np.float32, np.float64)):
                return float(value)
            if isinstance(value, (np.int32, np.int64)):
                return int(value)
            if isinstance(value, (np.bool_, bool)):
                return bool(value)
            if isinstance(value, dict):
                return {k: normalize(v) for k, v in value.items()}
            if isinstance(value, list):
                return [normalize(v) for v in value]
            return value
        return normalize(payload)

