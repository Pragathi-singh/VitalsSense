"""Real-time inference engine for webcam and video"""
import os
import sys
import time
import cv2
import numpy as np
from collections import deque
from pathlib import Path
from typing import Tuple, Optional, Dict
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.preprocessing.face_detector import FaceDetector
from src.signal_processing.signal_processor import SignalProcessor
from src.signal_processing.rppg_pipeline import (
    clean_roi_temporal,
    extract_green_dominant_signal,
    prepare_rppg_trace,
)
from src.signal_processing.respiratory_processor import RespiratoryProcessor
from src.signal_processing.hrv_processor import HrvProcessor
from src.signal_processing.wellness_metrics import WellnessAnalyzer
from src.config_loader import config
from src.logger import get_logger

logger = get_logger(__name__)

LIVE_DEBUG_SAVE = os.getenv('VITALSENSE_DEBUG', '0') == '1'
LIVE_VERBOSE_LOG = os.getenv('VITALSENSE_VERBOSE', '0') == '1'


def _tensor_stats(name: str, arr: np.ndarray) -> None:
    if not LIVE_VERBOSE_LOG and not LIVE_DEBUG_SAVE:
        return
    """Log tensor/array statistics for live ML diagnostics."""
    if arr is None:
        logger.info('%s shape=None nan=False', name)
        return
    data = np.asarray(arr, dtype=np.float32)
    has_nan = bool(np.any(np.isnan(data)))
    has_inf = bool(np.any(np.isinf(data)))
    logger.info(
        '%s shape=%s min=%.6f max=%.6f mean=%.6f nan=%s inf=%s sample=%s',
        name,
        data.shape,
        float(np.nanmin(data)) if data.size else 0.0,
        float(np.nanmax(data)) if data.size else 0.0,
        float(np.nanmean(data)) if data.size else 0.0,
        has_nan,
        has_inf,
        data.reshape(-1)[:10].tolist() if data.size else [],
    )


try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    import torch
    from final_ml_pipeline import TorchHybridRPPG
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    TorchHybridRPPG = None
    TORCH_AVAILABLE = False


def _roi_vector_from_debug_means(roi_means_dict: Dict) -> Optional[np.ndarray]:
    """Build a 9-D BGR vector from per-region RGB debug means."""
    if not isinstance(roi_means_dict, dict):
        return None
    try:
        forehead = roi_means_dict.get('forehead', [0.0, 0.0, 0.0])
        left_cheek = roi_means_dict.get('left_cheek', [0.0, 0.0, 0.0])
        right_cheek = roi_means_dict.get('right_cheek', [0.0, 0.0, 0.0])
        return np.array([
            float(forehead[2]), float(forehead[1]), float(forehead[0]),
            float(left_cheek[2]), float(left_cheek[1]), float(left_cheek[0]),
            float(right_cheek[2]), float(right_cheek[1]), float(right_cheek[0]),
        ], dtype=np.float32)
    except Exception:
        return None


def _robust_normalize_features(features: np.ndarray) -> np.ndarray:
    """Normalize each feature channel robustly using median and IQR."""
    med = np.median(features, axis=0, keepdims=True)
    q75 = np.percentile(features, 75, axis=0, keepdims=True)
    q25 = np.percentile(features, 25, axis=0, keepdims=True)
    scale = np.maximum(q75 - q25, 1e-6)
    normalized = np.clip((features - med) / scale, -5.0, 5.0)
    return normalized.astype(np.float32)


class InferenceEngine:
    """Real-time BPM prediction engine"""
    
    def __init__(self, model_path: str):
        self.model = None
        self.model_backend = None
        self.torch_device = None
        self.load_model(model_path)
        self.face_detector = FaceDetector()
        self.config = config
        
        self.window_size = config.get('inference.realtime_window', 300)
        self.step_size = config.get('inference.realtime_step', 30)
        self.confidence_threshold = config.get('inference.confidence_threshold', 0.7)
        
        self.frame_buffer = deque(maxlen=self.window_size)
        self.roi_buffer = deque(maxlen=self.window_size)
        self.bpm_history = deque(maxlen=12)
        self.hrv_processor = HrvProcessor()
        self.wellness_analyzer = WellnessAnalyzer()
        self.respiratory_processor: Optional[RespiratoryProcessor] = None
        self.bpm_median_window = deque(maxlen=5)
        self.ema_bpm = None
        self.smoothing_alpha = float(self.config.get('inference.ema_alpha', 0.25))
        self.validation_thresholds = {
            'min_bpm': float(self.config.get('inference.min_bpm', 45.0)),
            'max_bpm': float(self.config.get('inference.max_bpm', 180.0)),
            'min_quality': float(self.config.get('inference.min_quality', 0.20)),
            'min_fft_confidence': float(self.config.get('inference.min_fft_confidence', 0.30)),
            'min_face_stability': float(self.config.get('inference.min_face_stability', 0.45)),
            'min_illumination': float(self.config.get('inference.min_illumination', 0.45)),
            'max_ml_fft_diff': float(self.config.get('inference.max_ml_fft_diff', 18.0)),
            'max_ml_fft_diff_reject': float(self.config.get('inference.max_ml_fft_diff_reject', 45.0)),
            'ml_fft_hard_reject': bool(self.config.get('inference.ml_fft_hard_reject', False)),
        }
        self._model_param_count = self._count_model_parameters()
        self._torch_input_buffer = None
        self._feature_cache_key = None
        self._feature_cache: Optional[Tuple[np.ndarray, Dict[str, float]]] = None
        self.signal_processor = None
        fps = self.config.get('preprocessing.target_fps', 30)
        self.signal_processor = SignalProcessor(fps=fps)
        
        logger.info(
            'Inference engine initialized model=%s backend=%s params=%s debug_save=%s',
            model_path,
            self.model_backend,
            self._model_param_count,
            LIVE_DEBUG_SAVE,
        )

    def _count_model_parameters(self) -> int:
        if self.model is None:
            return 0
        try:
            if self.model_backend in ('torch', 'torchscript') and torch is not None:
                return sum(p.numel() for p in self.model.parameters())
        except Exception:
            pass
        return 0

    def load_model(self, model_path: str) -> None:
        """Load model from TensorFlow or PyTorch checkpoint."""
        self.model = None
        self.model_backend = None
        self.torch_device = None

        if torch is not None:
            try:
                payload = torch.load(model_path, map_location='cpu')
                if isinstance(payload, dict) and 'state_dict' in payload:
                    if TorchHybridRPPG is None:
                        raise RuntimeError(
                            'TorchHybridRPPG class unavailable. Ensure the repository root is on PYTHONPATH or the package import path is correct.'
                        )
                    model = TorchHybridRPPG(features=int(payload['input_shape'][-1]))
                    model.load_state_dict(payload['state_dict'])
                    model.eval()
                    self.torch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                    model.to(self.torch_device)
                    self.model = model
                    self.model_backend = 'torch'
                    logger.info(f'Torch checkpoint loaded from {model_path}')
                    return
            except Exception as exc:
                logger.debug(
                    f'Failed to load PyTorch checkpoint from {model_path}: {exc}',
                    exc_info=True,
                )

            try:
                model = torch.jit.load(model_path, map_location='cpu')
                model.eval()
                self.torch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                self.model = model
                self.model_backend = 'torchscript'
                logger.info(f'TorchScript model loaded from {model_path}')
                return
            except Exception as exc:
                logger.debug(
                    f'Failed to load TorchScript model from {model_path}: {exc}',
                    exc_info=True,
                )

        if tf is None:
            raise RuntimeError(
                f'TensorFlow is unavailable and {model_path} is not a PyTorch model. '
                'Verify that the checkpoint is a valid PyTorch dict or TorchScript file and that the repository root is on PYTHONPATH.'
            )

        self.model = tf.keras.models.load_model(model_path)
        self.model_backend = 'tensorflow'
        logger.info(f'TensorFlow model loaded from {model_path}')
    
    def predict_bpm(self, frame: np.ndarray) -> Tuple[Optional[float], float, Dict, Dict]:
        """
        Single frame inference.
        Returns: (bpm, confidence, metadata, extra_metrics)
        """
        metadata = {
            'face_detected': False,
            'window_complete': False,
            'valid_prediction': False
        }
        
        landmarks = self.face_detector.detect_face(frame)
        if landmarks is None:
            return None, 0.0, metadata, {}
        
        metadata['face_detected'] = True
        
        rgb_mean = self._extract_mean_rgb_features(frame, landmarks)
        if rgb_mean is None:
            return None, 0.0, metadata, {}
        
        self.roi_buffer.append(rgb_mean)
        
        if len(self.roi_buffer) < self.window_size:
            return None, 0.0, metadata, {}
        
        metadata['window_complete'] = True
        
        if self.signal_processor is None:
            fps = self.config.get('preprocessing.target_fps', 30)
            self.signal_processor = SignalProcessor(fps=fps)
        
        window_means = np.array(list(self.roi_buffer), dtype=np.float32)
        roi_input, algorithm_quality = self._prepare_window_features(window_means)
        
        if roi_input is None:
            return None, 0.0, metadata
        
        try:
            predicted_bpm = self._predict_model(roi_input)
            if predicted_bpm is None:
                return None, 0.0, metadata, {}
            predicted_bpm = float(np.clip(predicted_bpm, 30.0, 210.0))

            # Signal quality heuristics
            fused_signal = roi_input[0, :, 3]
            filtered_signal = roi_input[0, :, 4]
            quality = self.signal_processor.compute_signal_quality(filtered_signal)
            fused_quality = float(np.mean(list(algorithm_quality.values()))) if algorithm_quality else float(quality)
            confidence = float(np.clip(0.45 * quality + 0.35 * fused_quality, 0.0, 1.0))

            ml_bpm = float(predicted_bpm)
            fft_bpm, fft_confidence, _ = self.signal_processor.estimate_heart_rate_from_fft(filtered_signal)
            fft_bpm = float(np.clip(fft_bpm, 0.0, 220.0))
            ml_fft_diff = abs(ml_bpm - fft_bpm) if fft_bpm > 0 else float('inf')

            valid, validation_reason, fused_confidence = self._validate_prediction(
                ml_bpm=ml_bpm,
                fft_bpm=fft_bpm,
                fft_confidence=fft_confidence,
                quality=fused_quality,
                face_stability=1.0,
                illumination_stability=1.0,
                signal_variance=float(np.nanvar(filtered_signal)),
            )
            confidence = float(np.clip(confidence * 0.8 + fused_confidence * 0.2, 0.0, 1.0))

            debug_prediction = {
                'ml_bpm': ml_bpm,
                'fft_bpm': fft_bpm,
                'ml_fft_diff': ml_fft_diff,
                'fft_confidence': float(fft_confidence),
                'signal_quality': float(fused_quality),
                'validation_status': validation_reason,
                'prediction_confidence': float(confidence),
            }
            if not valid:
                return None, confidence, metadata, {
                    'heart_rate': None,
                    'signal_quality': float(fused_quality),
                    'confidence': confidence,
                    'debug': debug_prediction,
                }

            # Update history and smoothing
            metadata['valid_prediction'] = True
            self.bpm_history.append(ml_bpm)
            smoothed_bpm = self._smooth_bpm(ml_bpm)

            # Estimate respiratory rate from the filtered signal (low-frequency peak)
            try:
                freqs, mags = self.signal_processor.compute_fft_spectrum(filtered_signal)
                # respiratory band: 0.08 - 0.7 Hz (~5 - 42 breaths/min)
                resp_mask = (freqs >= 0.08) & (freqs <= 0.7)
                if np.any(resp_mask):
                    freqs_r = freqs[resp_mask]
                    mags_r = mags[resp_mask]
                    resp_peak = freqs_r[np.argmax(mags_r)]
                    respiratory_rate = float(np.clip(resp_peak * 60.0, 4.0, 60.0))
                else:
                    respiratory_rate = 0.0
            except Exception:
                respiratory_rate = 0.0

            # HRV estimate: approximate SDNN from BPM history
            hrv_ms = 0.0
            try:
                if len(self.bpm_history) >= 3:
                    bpms = np.array(list(self.bpm_history))
                    ibis = 60.0 / np.clip(bpms, 1e-3, None)  # seconds
                    sdnn = float(np.std(ibis)) * 1000.0  # ms
                    hrv_ms = float(sdnn)
                else:
                    hrv_ms = 0.0
            except Exception:
                hrv_ms = 0.0

            # Stress indicator heuristic: higher HR + lower HRV -> higher stress
            try:
                mean_bpm = float(np.mean(list(self.bpm_history))) if len(self.bpm_history) > 0 else smoothed_bpm
                hr_norm = np.clip((mean_bpm - 60.0) / 60.0, 0.0, 2.0)
                hrv_norm = np.clip(hrv_ms / 100.0, 0.0, 2.0)
                stress_score = float(np.clip(hr_norm * (1.0 - min(hrv_norm, 1.0)), 0.0, 1.0))
            except Exception:
                stress_score = 0.0

            # Health score: composite of quality, HRV, and stress
            try:
                hrv_score = np.clip(hrv_ms / 100.0, 0.0, 1.0)
                health_score = float(np.clip(0.5 * fused_quality + 0.3 * (1.0 - stress_score) + 0.2 * hrv_score, 0.0, 1.0))
            except Exception:
                health_score = float(np.clip(fused_quality, 0.0, 1.0))

            extra = {
                'heart_rate': smoothed_bpm,
                'respiratory_rate': respiratory_rate,
                'hrv_ms': hrv_ms,
                'stress_score': float(stress_score),
                'signal_quality': float(fused_quality),
                'health_score': float(health_score),
                'confidence': float(confidence),
                'ai_insight': None,
                'debug': debug_prediction,
            }

            return smoothed_bpm, confidence, metadata, extra
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return None, 0.0, metadata, {}

    def predict_from_buffer(self) -> Tuple[Optional[float], float]:
        """Predict BPM from current buffer"""
        if len(self.roi_buffer) < self.window_size:
            return None, 0.0
        
        if self.signal_processor is None:
            fps = self.config.get('preprocessing.target_fps', 30)
            self.signal_processor = SignalProcessor(fps=fps)
        
        window_means = np.array(list(self.roi_buffer), dtype=np.float32)
        roi_input, _ = self._prepare_window_features(window_means)
        if roi_input is None:
            return None, 0.0
        
        try:
            predicted_bpm = self._predict_model(roi_input)
            if predicted_bpm is None:
                return None, 0.0
            predicted_bpm = float(np.clip(predicted_bpm, 30.0, 210.0))
            
            quality = self.signal_processor.compute_signal_quality(roi_input[0, :, 4])
            return predicted_bpm, float(np.clip(quality, 0.0, 1.0))
        except Exception as e:
            logger.error(f"Error during buffer prediction: {e}")
            return None, 0.0

    def _extract_mean_rgb_features(self, frame: np.ndarray, landmarks: np.ndarray) -> Optional[np.ndarray]:
        """Extract 9-dimensional BGR means from forehead and cheek regions."""
        forehead, _, _ = self.face_detector.extract_roi_forehead(frame, landmarks)
        left_cheek, _, _, right_cheek, _, _ = self.face_detector.extract_roi_cheeks(frame, landmarks)
        if forehead is None or left_cheek is None or right_cheek is None:
            return None
        try:
            return np.concatenate([
                self._mean_bgr(forehead),
                self._mean_bgr(left_cheek),
                self._mean_bgr(right_cheek),
            ], axis=0)
        except Exception:
            return None

    def _extract_mean_rgb_features_for_buffering(
        self,
        frame: np.ndarray,
        session_id: Optional[str] = None,
        frame_index: Optional[int] = None,
    ):
        """
        Extract ROI RGB features for buffering and return debug metadata.
        Returns tuple (9-dim BGR vector, debug_info).
        """
        from pathlib import Path
        from datetime import datetime

        frame_h, frame_w = frame.shape[:2]
        debug_info = {
            'required_buffer_size': 60,
            'frame_width': int(frame_w),
            'frame_height': int(frame_h),
            'face_detected': False,
            'face_confidence': 0.0,
            'face_method': 'none',
            'face_box': None,
            'forehead_box': None,
            'left_cheek_box': None,
            'right_cheek_box': None,
            'forehead_status': 'missing',
            'left_cheek_status': 'missing',
            'right_cheek_status': 'missing',
            'roi_valid': False,
            'roi_confidence': {},
            'illumination_mean': 0.0,
            'roi_coverage': 0.0,
            'face_area': 0.0,
            'roi_area': 0.0,
            'roi_means': {},
            'signal_length': 0,
            'signal_variance': 0.0,
            'signal_valid': False,
            'landmark_count': 0,
            'rejection_reason': 'No face detected',
            'forehead_shape': (0, 0),
            'left_cheek_shape': (0, 0),
            'right_cheek_shape': (0, 0),
        }
        landmarks, face_confidence, face_method = self.face_detector.detect_face_with_metadata(
            frame,
            frame_index=int(frame_index or 0),
        )
        debug_info['face_confidence'] = float(face_confidence)
        debug_info['face_method'] = face_method
        if landmarks is None:
            debug_info['rejection_reason'] = 'No face detected'
            return None, debug_info

        debug_info['face_detected'] = True
        if isinstance(landmarks, np.ndarray):
            debug_info['landmark_count'] = int(landmarks.shape[0]) if landmarks.ndim == 2 else 1

        face_box = self._get_face_box(landmarks, frame.shape)
        if face_box is not None:
            x, y, bw, bh = [int(v) for v in face_box.tolist()]
            crop = frame[max(0, y):y + bh, max(0, x):x + bw]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size > 0 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var()) if gray.size > 0 else 0.0
        debug_info['frame_sharpness'] = sharpness
        debug_info['frame_sharpness_ok'] = sharpness >= 45.0

        roi_means = self._extract_mean_rgb_features(frame, landmarks)
        debug_info.update(self._build_roi_debug_info(frame, landmarks, roi_means))

        # If direct ROI mean extraction failed but ROI debug indicates valid ROIs,
        # synthesize a 9-D mean vector from the per-region debug means so buffering
        # still receives numeric temporal features.
        if roi_means is None and debug_info.get('roi_valid'):
            roi_means = _roi_vector_from_debug_means(debug_info.get('roi_means', {}))
            if roi_means is not None:
                logger.info(
                    'RGB_DEBUG session=%s frame=%s synthesized_from_debug=True vector=%s',
                    session_id or 'nosession',
                    frame_index,
                    roi_means.tolist(),
                )

        if LIVE_VERBOSE_LOG and roi_means is not None and roi_means.shape == (9,):
            logger.info(
                'RGB_DEBUG session=%s frame=%s vector=%s',
                session_id or 'nosession',
                frame_index,
                roi_means.tolist(),
            )

        if not LIVE_DEBUG_SAVE:
            return roi_means, debug_info
        try:
            debug_dir = Path('debug_inputs') / 'detections'
            debug_dir.mkdir(parents=True, exist_ok=True)
            annotated = frame.copy()
            boxes = [debug_info.get('face_box'), debug_info.get('forehead_box'), debug_info.get('left_cheek_box'), debug_info.get('right_cheek_box')]
            colors = [(0,255,0),(255,165,0),(0,0,255),(255,0,255)]
            for b, c in zip(boxes, colors):
                if b is not None:
                    try:
                        if isinstance(b, (list, tuple, np.ndarray)):
                            if len(b) == 4:
                                x, y, w, h = [int(v) for v in b]
                                cv2.rectangle(annotated, (x, y), (x + w, y + h), c, 2)
                    except Exception:
                        pass
            out_path = debug_dir / f'detect_{datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")}.jpg'
            cv2.imwrite(str(out_path), annotated)
            logger.info(f"Saved detection debug image: {out_path}")
        except Exception as e:
            logger.debug(f"Failed saving detection debug image: {e}")

        try:
            session_dir = session_id or 'nosession'
            timestamp_key = frame_index if frame_index is not None else int(time.time() * 1000)
            face_dir = Path('debug_output') / 'faces' / session_dir
            roi_dir = Path('debug_output') / 'rois' / session_dir
            face_dir.mkdir(parents=True, exist_ok=True)
            roi_dir.mkdir(parents=True, exist_ok=True)

            annotated = frame.copy()
            if landmarks is not None and isinstance(landmarks, np.ndarray) and landmarks.ndim == 2:
                points = (landmarks[:, :2] * np.array([frame.shape[1], frame.shape[0]])).astype(int)
                for px, py in points:
                    if 0 <= px < frame.shape[1] and 0 <= py < frame.shape[0]:
                        cv2.circle(annotated, (px, py), 1, (0, 255, 0), -1)

            annotated_path = face_dir / f'detect_{timestamp_key:04d}.jpg'
            cv2.imwrite(str(annotated_path), annotated)
            logger.info(f"SAVED_FACE_DEBUG session={session_id} frame_index={frame_index} path={annotated_path}")

            for region_name, region_box in [
                ('face', debug_info.get('face_box')),
                ('forehead', debug_info.get('forehead_box')),
                ('left_cheek', debug_info.get('left_cheek_box')),
                ('right_cheek', debug_info.get('right_cheek_box')),
            ]:
                if region_box is not None and len(region_box) == 4:
                    try:
                        x, y, w, h = [int(v) for v in region_box]
                        crop = frame[y:y + h, x:x + w]
                        if crop is not None and crop.size > 0:
                            crop_path = roi_dir / f'{region_name}_{timestamp_key:04d}.jpg'
                            cv2.imwrite(str(crop_path), crop)
                            logger.info(f"SAVED_ROI_DEBUG session={session_id} frame_index={frame_index} region={region_name} path={crop_path}")
                    except Exception:
                        pass
        except Exception as e:
            logger.error(f"ROI_DEBUG_SAVE_ERROR session={session_id} frame_index={frame_index} error={e}")

        return roi_means, debug_info
    
    def _predict_from_window(
        self,
        window_means: np.ndarray,
        *,
        face_stability: float = 1.0,
        illumination_stability: float = 1.0,
        motion_score: float = 1.0,
        roi_coverage: float = 1.0,
        fft_tracker=None,
    ) -> Tuple[Optional[float], float, Dict, Dict]:
        """
        Predict from a pre-accumulated window of frame means.
        Used for session-buffered predictions.
        Returns: (bpm, confidence, metadata, extra_metrics)
        """
        metadata = {
            'face_detected': True,
            'window_complete': True,
            'valid_prediction': False
        }
        
        if self.signal_processor is None:
            fps = self.config.get('preprocessing.target_fps', 30)
            self.signal_processor = SignalProcessor(fps=fps)
        
        _tensor_stats('MODEL_WINDOW_DEBUG', window_means)
        logger.info('MODEL_WINDOW_DEBUG length=%s features=9', window_means.shape[0])

        roi_input, algorithm_quality = self._prepare_window_features(window_means)
        
        if roi_input is None:
            logger.error('WINDOW_FEATURE_PREPARATION_FAILED')
            return None, 0.0, metadata, {'debug': {'rejection_reason': 'Window feature preparation failed'}}
        
        try:
            t0 = time.perf_counter()
            predicted_bpm = self._predict_model(roi_input)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            logger.info('MODEL_OUTPUT_DEBUG inference_ms=%.1f', infer_ms)
            if predicted_bpm is None:
                return None, 0.0, metadata, {'debug': {'rejection_reason': 'Model returned no prediction'}}
            predicted_bpm = float(np.clip(predicted_bpm, 30.0, 210.0))

            # Extract filtered signal for quality metrics
            fused_signal = roi_input[0, :, 3]
            filtered_signal = roi_input[0, :, 4]
            
            ml_bpm = float(predicted_bpm)

            fft_debug: Dict[str, float] = {}
            try:
                fft_freqs, fft_mags = self.signal_processor.compute_fft_spectrum(filtered_signal)
                if fft_tracker is not None:
                    fft_peak_bpm, fft_confidence, fft_debug = fft_tracker.estimate(
                        self.signal_processor,
                        filtered_signal,
                        ml_hint_bpm=ml_bpm,
                    )
                else:
                    fft_peak_bpm, fft_confidence, fft_debug = self.signal_processor.estimate_heart_rate_from_fft(
                        filtered_signal,
                        prior_bpm=ml_bpm,
                    )
                logger.info(
                    'FFT_DEBUG dominant_frequency=%.3f fft_bpm=%.2f peak_power=%.6f spectral_confidence=%.3f',
                    fft_debug.get('dominant_frequency_hz', 0.0),
                    fft_debug.get('fft_bpm', 0.0),
                    fft_debug.get('peak_power', 0.0),
                    fft_debug.get('spectral_confidence', 0.0),
                )
            except Exception as e:
                logger.error(f'FFT failure: {e}')
                fft_freqs, fft_mags, fft_peak_bpm, fft_confidence = np.array([]), np.array([]), 0.0, 0.0

            fft_bpm = float(np.clip(fft_peak_bpm, 0.0, 220.0))
            ml_fft_diff = abs(ml_bpm - fft_bpm) if fft_bpm > 0 else float('inf')

            signal_length = int(filtered_signal.shape[0])
            signal_variance = float(np.nanvar(filtered_signal))
            signal_valid = not np.any(np.isnan(filtered_signal)) and signal_variance > 1e-6

            temporal_consistency = 1.0
            if len(self.bpm_history) >= 2:
                recent = np.asarray(list(self.bpm_history)[-5:], dtype=np.float32)
                temporal_consistency = float(np.clip(1.0 - np.std(recent) / 18.0, 0.0, 1.0))

            bpm_stability_score = temporal_consistency
            periodicity_score, periodicity_info = self.signal_processor.compute_periodicity_score(
                filtered_signal,
                expected_bpm=ml_bpm,
            )
            harmonic_score = float(fft_debug.get('harmonic_score', 0.0))
            roi_stability = float(np.clip(0.5 * face_stability + 0.5 * roi_coverage, 0.0, 1.0))
            quality = self.signal_processor.compute_enhanced_signal_quality(
                filtered_signal,
                periodicity_score=periodicity_score,
                harmonic_score=harmonic_score,
                motion_score=float(motion_score),
                roi_stability=roi_stability,
                bpm_stability=bpm_stability_score,
                spectral_confidence=float(fft_confidence),
            )
            fused_quality = float(np.mean(list(algorithm_quality.values()))) if algorithm_quality else float(quality)
            fused_quality = float(np.clip(0.55 * quality + 0.45 * fused_quality, 0.0, 1.0))
            confidence = float(np.clip(0.6 * quality + 0.4 * fused_quality, 0.0, 1.0))
            composite_conf = self.signal_processor.compute_composite_confidence(
                signal_variance=float(signal_variance),
                spectral_confidence=float(fft_confidence),
                motion_score=float(motion_score),
                roi_quality=roi_stability,
                temporal_consistency=temporal_consistency,
                bpm_stability_score=bpm_stability_score,
                illumination_stability=float(illumination_stability),
                periodicity_score=periodicity_score,
                harmonic_score=harmonic_score,
            )

            valid, validation_reason, fused_confidence = self._validate_prediction(
                ml_bpm=ml_bpm,
                fft_bpm=fft_bpm,
                fft_confidence=float(fft_confidence),
                quality=fused_quality,
                face_stability=float(face_stability),
                illumination_stability=float(illumination_stability),
                signal_variance=float(signal_variance),
            )
            confidence = float(np.clip(0.55 * composite_conf + 0.25 * fused_confidence + 0.20 * confidence, 0.0, 1.0))
            debug_data_extra = {
                'ml_bpm': ml_bpm,
                'fft_bpm': fft_bpm,
                'ml_fft_diff': ml_fft_diff,
                'validation_status': validation_reason,
                'validation_confidence': fused_confidence,
            }
            logger.info(
                'MODEL_BPM_DEBUG ml_bpm=%.3f fft_bpm=%.3f diff=%.2f valid=%s reason=%s',
                ml_bpm,
                fft_bpm,
                ml_fft_diff if np.isfinite(ml_fft_diff) else -1.0,
                valid,
                validation_reason,
            )
            logger.info(
                'MODEL_CONFIDENCE_DEBUG quality=%.3f fused_conf=%.3f prediction_conf=%.3f',
                fused_quality,
                fused_confidence,
                confidence,
            )

            if not valid:
                debug_data = {
                    'fft_freqs': fft_freqs.tolist() if hasattr(fft_freqs, 'tolist') else [],
                    'fft_mags': fft_mags.tolist() if hasattr(fft_freqs, 'tolist') else [],
                    'fft_peak_bpm': fft_bpm,
                    'fft_confidence': float(np.clip(fft_confidence, 0.0, 1.0)),
                    'signal_quality': float(fused_quality),
                    'prediction_confidence': float(confidence),
                    'ml_bpm': ml_bpm,
                    'bpm_source': 'ml_rejected',
                    **debug_data_extra,
                    'rejection_reason': validation_reason,
                    'validation_status': validation_reason,
                }
                return None, confidence, metadata, {'debug': debug_data}

            band_mask = (fft_freqs >= self.signal_processor.bandpass_low) & (fft_freqs <= self.signal_processor.bandpass_high)
            band_mags = fft_mags[band_mask] if np.any(band_mask) else np.array([])
            signal_power = float(np.sum(band_mags ** 2)) if band_mags.size else 0.0
            noise_power = float(np.sum(fft_mags[~band_mask] ** 2)) if fft_mags.size else 0.0
            snr = float(signal_power / (noise_power + 1e-8))
            snr_score = float(np.clip(snr / (1.0 + snr), 0.0, 1.0))

            signal_length = int(filtered_signal.shape[0])
            signal_variance = float(np.nanvar(filtered_signal))
            signal_valid = not np.any(np.isnan(filtered_signal)) and signal_variance > 1e-6
            logger.info(f'FFT_STATS length={signal_length} variance={signal_variance:.6f} valid={signal_valid} peak_bpm={fft_peak_bpm:.2f} confidence={fft_confidence:.3f} quality={quality:.3f}')

            metadata['valid_prediction'] = True
            self.bpm_history.append(ml_bpm)
            smoothed_bpm = ml_bpm

            try:
                display_trace, _ = prepare_rppg_trace(clean_roi_temporal(window_means))
            except Exception:
                display_trace = filtered_signal

            if self.respiratory_processor is None:
                self.respiratory_processor = RespiratoryProcessor(fps=self.signal_processor.fps)
            else:
                self.respiratory_processor.set_fps(self.signal_processor.fps)

            multi_vitals = self._compute_multi_vitals(
                filtered_signal=filtered_signal,
                display_trace=display_trace,
                smoothed_bpm=smoothed_bpm,
                fused_quality=fused_quality,
                confidence=confidence,
                motion_score=motion_score,
                bpm_stability_score=bpm_stability_score,
                periodicity_score=periodicity_score,
                fft_confidence=float(fft_confidence),
            )
            respiratory_rate = multi_vitals.get('respiratory_rate')
            hrv_ms = multi_vitals.get('hrv_ms')
            stress_score = multi_vitals.get('stress_score')
            stress_state = multi_vitals.get('stress_state', 'Insufficient signal')
            perfusion_score = multi_vitals.get('perfusion_score')
            health_score = float(np.clip(fused_quality, 0.0, 1.0))
            if hrv_ms is not None:
                hrv_score = np.clip(float(hrv_ms) / 100.0, 0.0, 1.0)
                stress_component = float(stress_score) if stress_score is not None else 0.5
                health_score = float(np.clip(
                    0.45 * fused_quality + 0.25 * (1.0 - stress_component) + 0.20 * hrv_score + 0.10 * (perfusion_score or 0.5),
                    0.0,
                    1.0,
                ))

            debug_data = {
                'raw_signal': display_trace[-80:].tolist(),
                'filtered_signal': filtered_signal[-80:].tolist(),
                'normalized_signal': display_trace[-80:].tolist(),
                'fft_freqs': fft_freqs.tolist() if hasattr(fft_freqs, 'tolist') else [],
                'fft_mags': fft_mags.tolist() if hasattr(fft_mags, 'tolist') else [],
                'fft_peak_hz': float(fft_peak_bpm / 60.0) if fft_peak_bpm else 0.0,
                'fft_peak_bpm': float(fft_peak_bpm),
                'fft_confidence': float(np.clip(fft_confidence, 0.0, 1.0)),
                'snr': float(snr_score),
                'algorithm_quality': {k: float(v) for k, v in algorithm_quality.items()} if isinstance(algorithm_quality, dict) else {},
                'signal_quality': float(fused_quality),
                'signal_length': signal_length,
                'signal_variance': signal_variance,
                'signal_valid': signal_valid,
                'prediction_confidence': float(confidence),
                'confidence_percent': int(round(confidence * 100)),
                'quality_score': float(fused_quality),
                'signal_quality_percent': int(round(fused_quality * 100)),
                'ml_bpm': ml_bpm,
                'bpm_source': 'ml',
                'validation_status': validation_reason,
                'rejection_reason': 'Signal accepted',
                'ml_fft_diff': ml_fft_diff,
                'spectral_confidence': float(fft_debug.get('spectral_confidence', fft_confidence)),
                'dominant_frequency_hz': float(fft_debug.get('dominant_frequency_hz', 0.0)),
                'previous_fft_bpm': float(fft_debug.get('previous_fft_bpm', 0.0)),
                'rejected_peaks': fft_debug.get('rejected_peaks', []),
                'periodicity_score': float(periodicity_score),
                'harmonic_score': harmonic_score,
                'primary_peak': float(fft_debug.get('primary_peak', 0.0)),
                'harmonic_peak': float(fft_debug.get('harmonic_peak', 0.0)),
                'subharmonic_rejected': bool(fft_debug.get('subharmonic_rejected', False)),
                **multi_vitals.get('debug_fields', {}),
            }

            if LIVE_DEBUG_SAVE:
                self._save_signal_debug_images(debug_data)

            extra = {
                'heart_rate': smoothed_bpm,
                'respiratory_rate': respiratory_rate,
                'respiratory_valid': multi_vitals.get('respiratory_valid', False),
                'respiratory_confidence': multi_vitals.get('respiratory_confidence', 0.0),
                'respiratory_quality': multi_vitals.get('respiratory_quality', 0.0),
                'respiratory_trend': multi_vitals.get('respiratory_trend', 'insufficient'),
                'hrv_ms': hrv_ms,
                'hrv_valid': multi_vitals.get('hrv_valid', False),
                'sdnn_ms': multi_vitals.get('sdnn_ms'),
                'rmssd_ms': multi_vitals.get('rmssd_ms'),
                'hrv_trend': multi_vitals.get('hrv_trend', 'insufficient'),
                'stress_score': stress_score,
                'stress_state': stress_state,
                'stress_valid': multi_vitals.get('stress_valid', False),
                'stress_trend': multi_vitals.get('stress_trend', 'insufficient'),
                'perfusion_score': perfusion_score,
                'perfusion_valid': multi_vitals.get('perfusion_valid', False),
                'perfusion_percent': multi_vitals.get('perfusion_percent', 0),
                'perfusion_trend': multi_vitals.get('perfusion_trend', 'insufficient'),
                'signal_quality': float(fused_quality),
                'health_score': float(health_score),
                'confidence': float(confidence),
                'ai_insight': None,
                'debug': debug_data,
            }

            return smoothed_bpm, confidence, metadata, extra
        except Exception as e:
            logger.error(f"Error during window prediction: {e}")
            return None, 0.0, metadata, {'debug': {'rejection_reason': f'Error during prediction: {e}'}}

    @staticmethod
    def _mean_bgr(roi: np.ndarray) -> np.ndarray:
        return np.mean(roi.reshape(-1, 3), axis=0).astype(np.float32)

    def _get_face_box(self, landmarks: np.ndarray, frame_shape: tuple) -> Optional[np.ndarray]:
        h, w = frame_shape[:2]
        if landmarks is None:
            return None
        if landmarks.ndim == 1 and landmarks.size == 4:
            bbox = np.array([int(v) for v in landmarks.tolist()], dtype=np.int32)
            return bbox
        points = landmarks[:, :2] * np.array([w, h])
        x_min, y_min = points.min(axis=0).astype(int)
        x_max, y_max = points.max(axis=0).astype(int)
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(w, x_max)
        y_max = min(h, y_max)
        if x_max <= x_min or y_max <= y_min:
            return None
        return np.array([x_min, y_min, x_max - x_min, y_max - y_min], dtype=np.int32)

    @staticmethod
    def _box_to_rect(box):
        if box is None or len(box) != 4:
            return None
        x, y, w, h = [int(v) for v in box]
        if w > 0 and h > 0:
            return np.array([x, y, w, h], dtype=np.int32)
        if box[2] > box[0] and box[3] > box[1]:
            return np.array([x, y, w - x, h - y], dtype=np.int32)
        return None

    def _area(self, box) -> int:
        if box is None or len(box) != 4:
            return 0
        x, y, w, h = [int(v) for v in box]
        if w > 0 and h > 0:
            return w * h
        if box[2] > box[0] and box[3] > box[1]:
            return max(0, box[2] - box[0]) * max(0, box[3] - box[1])
        return 0

    def _build_roi_debug_info(self, frame: np.ndarray, landmarks: np.ndarray, roi_means: Optional[np.ndarray]) -> Dict:
        debug = {
            'face_detected': True,
            'face_box': None,
            'forehead_box': None,
            'left_cheek_box': None,
            'right_cheek_box': None,
                'forehead_shape': (0, 0),
                'left_cheek_shape': (0, 0),
                'right_cheek_shape': (0, 0),
            'forehead_status': 'missing',
            'left_cheek_status': 'missing',
            'right_cheek_status': 'missing',
            'roi_valid': False,
            'roi_confidence': {},
            'illumination_mean': 0.0,
            'roi_coverage': 0.0,
            'face_area': 0.0,
            'roi_area': 0.0,
        }
        face_box = self._get_face_box(landmarks, frame.shape[:2])
        debug['face_box'] = face_box.tolist() if face_box is not None else None

        forehead_roi, forehead_box, forehead_status = self.face_detector.extract_roi_forehead(frame, landmarks)
        left_cheek_roi, left_cheek_box, left_cheek_status, right_cheek_roi, right_cheek_box, right_cheek_status = self.face_detector.extract_roi_cheeks(frame, landmarks)

        debug['forehead_box'] = self._box_to_rect(forehead_box)
        debug['left_cheek_box'] = self._box_to_rect(left_cheek_box)
        debug['right_cheek_box'] = self._box_to_rect(right_cheek_box)
        debug['forehead_status'] = forehead_status
        debug['left_cheek_status'] = left_cheek_status
        debug['right_cheek_status'] = right_cheek_status

        debug['face_area'] = float(face_box[2] * face_box[3]) if face_box is not None else 0.0
        debug['roi_area'] = float(
            self._area(forehead_box)
            + self._area(left_cheek_box)
            + self._area(right_cheek_box)
        )
        debug['roi_coverage'] = float(np.clip(debug['roi_area'] / max(debug['face_area'], 1.0), 0.0, 1.0))

        rois = [forehead_roi, left_cheek_roi, right_cheek_roi]
        roi_names = ['forehead', 'left_cheek', 'right_cheek']
        if all(roi is not None and roi.size > 0 for roi in rois):
            debug['roi_valid'] = True
            brightness_scores = []
            roi_confidence = {}
            roi_means = {}
            roi_areas = {}
            roi_status = {}
            for name, roi in zip(roi_names, rois):
                debug[f'{name}_shape'] = (int(roi.shape[0]), int(roi.shape[1]))
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                brightness = float(np.mean(gray))
                brightness_scores.append(brightness)
                roi_confidence[name] = float(np.clip(np.mean(gray) / 255.0, 0.0, 1.0))
                mean_rgb = self._mean_bgr(roi)
                roi_means[name] = [float(mean_rgb[2]), float(mean_rgb[1]), float(mean_rgb[0])]
                roi_areas[name] = float(roi.shape[0] * roi.shape[1])
                roi_status[name] = debug[f'{name}_status']
            debug['illumination_mean'] = float(np.clip(np.mean(brightness_scores) / 255.0, 0.0, 1.0))
            debug['roi_confidence'] = roi_confidence
            debug['roi_means'] = roi_means
            debug['roi_areas'] = roi_areas
            debug['roi_brightness'] = {
                name: float(np.clip(brightness_scores[i] / 255.0, 0.0, 1.0))
                for i, name in enumerate(roi_names)
            }
            debug['roi_status'] = roi_status
            if LIVE_VERBOSE_LOG:
                logger.info(
                    f"ROI_DEBUG coverage={debug['roi_coverage']:.3f} illumination={debug['illumination_mean']:.3f}"
                )
            if LIVE_DEBUG_SAVE:
                self._save_latest_roi_images(frame, debug)
        else:
            debug['roi_valid'] = False
            debug['illumination_mean'] = 0.0
            debug['roi_confidence'] = {
                'forehead': 0.0,
                'left_cheek': 0.0,
                'right_cheek': 0.0,
            }
            debug['roi_means'] = {
                'forehead': [0.0, 0.0, 0.0],
                'left_cheek': [0.0, 0.0, 0.0],
                'right_cheek': [0.0, 0.0, 0.0],
            }
            debug['roi_areas'] = {
                'forehead': 0.0,
                'left_cheek': 0.0,
                'right_cheek': 0.0,
            }

        if not debug['roi_valid']:
            debug['rejection_reason'] = 'ROI extraction failed'

        return debug

    def _save_latest_roi_images(self, frame: np.ndarray, debug: Dict) -> None:
        try:
            roi_dir = Path('debug_output') / 'rois' / 'latest'
            roi_dir.mkdir(parents=True, exist_ok=True)
            for region in ['forehead', 'left_cheek', 'right_cheek']:
                box = debug.get(f'{region}_box')
                if box is not None and len(box) == 4:
                    x, y, w, h = [int(v) for v in box]
                    roi = frame[y:y + h, x:x + w]
                    if roi is not None and roi.size > 0:
                        out_path = roi_dir / f'latest_{region}.jpg'
                        cv2.imwrite(str(out_path), roi)
                        logger.info(f'ROI_IMAGE_SAVED region={region} path={out_path}')
        except Exception as e:
            logger.error(f'ROI_IMAGE_SAVE_ERROR {e}')

    def _save_signal_debug_images(self, debug_data: Dict) -> None:
        try:
            signal_dir = Path('debug_output') / 'signals' / 'latest'
            signal_dir.mkdir(parents=True, exist_ok=True)

            raw_signal = debug_data.get('raw_signal', [])
            fft_freqs = debug_data.get('fft_freqs', [])
            fft_mags = debug_data.get('fft_mags', [])

            if raw_signal:
                plt.figure(figsize=(10, 3))
                plt.plot(raw_signal, color='green')
                plt.title('Latest Raw PPG Signal')
                plt.xlabel('Sample')
                plt.ylabel('Amplitude')
                plt.tight_layout()
                waveform_path = signal_dir / 'latest_waveform.png'
                plt.savefig(str(waveform_path), dpi=150)
                plt.close()
                logger.info(f'SIGNAL_WAVEFORM_SAVED path={waveform_path}')

            if fft_freqs and fft_mags:
                plt.figure(figsize=(10, 3))
                plt.plot(fft_freqs, fft_mags, color='blue')
                plt.title('Latest FFT Spectrum')
                plt.xlabel('Frequency (Hz)')
                plt.ylabel('Magnitude')
                plt.tight_layout()
                fft_path = signal_dir / 'latest_fft.png'
                plt.savefig(str(fft_path), dpi=150)
                plt.close()
                logger.info(f'SIGNAL_FFT_SAVED path={fft_path}')
        except Exception as e:
            logger.error(f'SIGNAL_IMAGE_SAVE_ERROR {e}')

    def compute_buffer_signal_diagnostics(
        self,
        window_means: np.ndarray,
        *,
        run_fft: bool = True,
        include_series: bool = False,
        fft_tracker=None,
        ml_hint_bpm: Optional[float] = None,
    ) -> Dict:
        """Compute live signal/FFT diagnostics from a partial or full RGB buffer."""
        diagnostics = {
            'signal_length': 0,
            'signal_variance': 0.0,
            'signal_valid': False,
            'fft_active': False,
            'fft_confidence': 0.0,
            'fft_peak_bpm': 0.0,
            'raw_signal': [],
            'filtered_signal': [],
            'fft_freqs': [],
            'fft_mags': [],
        }
        if window_means is None or len(window_means) < 5:
            return diagnostics

        if self.signal_processor is None:
            fps = self.config.get('preprocessing.target_fps', 30)
            self.signal_processor = SignalProcessor(fps=fps)

        window_means = np.asarray(window_means, dtype=np.float32)
        diagnostics['signal_length'] = int(window_means.shape[0])
        try:
            green_signal = window_means[:, [1, 4, 7]].mean(axis=1)
            diagnostics['signal_variance'] = float(np.var(green_signal))
            diagnostics['signal_valid'] = diagnostics['signal_variance'] > 1e-6
            if include_series:
                diagnostics['raw_signal'] = green_signal[-80:].tolist()

            if run_fft and diagnostics['signal_valid'] and window_means.shape[0] >= 30:
                roi_input, _ = self._prepare_window_features(window_means)
                if roi_input is not None:
                    filtered_signal = roi_input[0, :, 4]
                    if include_series:
                        diagnostics['filtered_signal'] = filtered_signal[-80:].tolist()
                    diagnostics['signal_variance'] = float(np.nanvar(filtered_signal))
                    diagnostics['signal_valid'] = diagnostics['signal_variance'] > 1e-6
                    fft_freqs, fft_mags = self.signal_processor.compute_fft_spectrum(filtered_signal)
                    if fft_tracker is not None:
                        fft_bpm, fft_conf, fft_debug = fft_tracker.estimate(
                            self.signal_processor,
                            filtered_signal,
                            ml_hint_bpm=ml_hint_bpm,
                        )
                    else:
                        fft_bpm, fft_conf, fft_debug = self.signal_processor.estimate_heart_rate_from_fft(
                            filtered_signal,
                            prior_bpm=ml_hint_bpm,
                        )
                    nyquist = float(self.signal_processor.fps / 2.0)
                    peak_hz = float(fft_debug.get('dominant_frequency_hz', 0.0))
                    if include_series:
                        diagnostics['fft_freqs'] = fft_freqs[::2].tolist()
                        diagnostics['fft_mags'] = fft_mags[::2].tolist()
                        try:
                            norm_trace, _ = prepare_rppg_trace(clean_roi_temporal(window_means))
                            diagnostics['normalized_signal'] = norm_trace[-80:].tolist()
                        except Exception:
                            diagnostics['normalized_signal'] = filtered_signal[-80:].tolist()
                    diagnostics['fft_peak_bpm'] = float(fft_bpm)
                    diagnostics['fft_confidence'] = float(fft_conf)
                    diagnostics['spectral_confidence'] = float(fft_debug.get('spectral_confidence', fft_conf))
                    diagnostics['dominant_frequency_hz'] = peak_hz
                    diagnostics['fft_active'] = len(fft_freqs) > 0 and fft_conf > 0.0
                    diagnostics['nyquist_hz'] = nyquist
                    logger.info(
                        'FFT_DEBUG dominant_frequency=%.3f fft_bpm=%.2f peak_power=%.6f spectral_confidence=%.3f fps=%.2f',
                        peak_hz,
                        float(fft_bpm),
                        float(fft_debug.get('peak_power', 0.0)),
                        float(fft_debug.get('spectral_confidence', fft_conf)),
                        float(self.signal_processor.fps),
                    )
        except Exception as exc:
            logger.error(f'SIGNAL_DEBUG failure: {exc}')
        return diagnostics

    def record_bpm_for_hrv(self, bpm: float) -> None:
        """Append displayed BPM to history for HRV (called when HR is valid)."""
        if bpm is not None and 45.0 <= float(bpm) <= 180.0:
            self.bpm_history.append(float(bpm))

    def compute_session_vitals(
        self,
        window_means: np.ndarray,
        *,
        heart_rate: float,
        confidence: float,
        quality: float,
        motion_score: float = 1.0,
        face_stability: float = 1.0,
        roi_coverage: float = 1.0,
        illumination_stability: float = 1.0,
        fft_confidence: float = 0.0,
    ) -> Dict:
        """Compute multi-vitals from buffer without running ML (every live frame)."""
        if window_means is None or len(window_means) < 20:
            return {}
        if self.signal_processor is None:
            fps = self.config.get('preprocessing.target_fps', 30)
            self.signal_processor = SignalProcessor(fps=fps)
        roi_input, _ = self._prepare_window_features(window_means)
        if roi_input is None:
            return {}
        filtered_signal = roi_input[0, :, 4]
        try:
            display_trace, _ = prepare_rppg_trace(clean_roi_temporal(window_means))
        except Exception:
            display_trace = filtered_signal
        periodicity_score, _ = self.signal_processor.compute_periodicity_score(
            filtered_signal,
            expected_bpm=heart_rate,
        )
        if self.respiratory_processor is None:
            self.respiratory_processor = RespiratoryProcessor(fps=self.signal_processor.fps)
        else:
            self.respiratory_processor.set_fps(self.signal_processor.fps)
        bpm_stability = 1.0
        if len(self.bpm_history) >= 2:
            recent = np.asarray(list(self.bpm_history)[-6:], dtype=np.float32)
            bpm_stability = float(np.clip(1.0 - np.std(recent) / 12.0, 0.0, 1.0))
        return self._compute_multi_vitals(
            filtered_signal=filtered_signal,
            display_trace=display_trace,
            smoothed_bpm=float(heart_rate),
            fused_quality=float(quality),
            confidence=float(confidence),
            motion_score=float(motion_score),
            bpm_stability_score=bpm_stability,
            periodicity_score=periodicity_score,
            fft_confidence=float(fft_confidence or 0.0),
        )

    def _compute_multi_vitals(
        self,
        *,
        filtered_signal: np.ndarray,
        display_trace: np.ndarray,
        smoothed_bpm: float,
        fused_quality: float,
        confidence: float,
        motion_score: float,
        bpm_stability_score: float,
        periodicity_score: float,
        fft_confidence: float,
    ) -> Dict:
        """Derive RR, HRV, stress state, and perfusion from real rPPG signals."""
        resp = {}
        if self.respiratory_processor is not None:
            resp = self.respiratory_processor.estimate(
                filtered_signal,
                baseline_trace=display_trace,
                signal_quality=fused_quality,
                gate_confidence=confidence,
            )
        hrv = self.hrv_processor.compute(
            list(self.bpm_history),
            signal_quality=fused_quality,
            gate_confidence=confidence,
        )
        resp_stability = 0.7 if resp.get('respiratory_trend') == 'stable' else 0.45
        perf = self.wellness_analyzer.compute_perfusion(
            filtered_signal,
            periodicity_score=periodicity_score,
            motion_score=motion_score,
            signal_quality=fused_quality,
            spectral_confidence=fft_confidence,
        )
        stress = self.wellness_analyzer.infer_stress_state(
            heart_rate=smoothed_bpm,
            hrv_sdnn=hrv.get('sdnn_ms'),
            respiratory_rate=resp.get('respiratory_rate'),
            bpm_stability=bpm_stability_score,
            respiratory_stability=resp_stability,
            motion_score=motion_score,
            signal_quality=fused_quality,
            confidence=confidence,
        )
        debug_fields = {}
        if resp.get('resp_debug'):
            debug_fields['resp_debug'] = resp['resp_debug']
        if hrv.get('hrv_debug'):
            debug_fields['hrv_debug'] = hrv['hrv_debug']
        if perf.get('perfusion_debug'):
            debug_fields['perfusion_debug'] = perf['perfusion_debug']
        debug_fields['stress_state'] = stress.get('stress_state')
        return {
            'respiratory_rate': resp.get('respiratory_rate'),
            'respiratory_valid': resp.get('respiratory_valid', False),
            'respiratory_confidence': resp.get('respiratory_confidence', 0.0),
            'respiratory_quality': resp.get('respiratory_quality', 0.0),
            'respiratory_trend': resp.get('respiratory_trend', 'insufficient'),
            'hrv_ms': hrv.get('hrv_ms'),
            'hrv_valid': hrv.get('hrv_valid', False),
            'sdnn_ms': hrv.get('sdnn_ms'),
            'rmssd_ms': hrv.get('rmssd_ms'),
            'hrv_trend': hrv.get('hrv_trend', 'insufficient'),
            'stress_score': stress.get('stress_score'),
            'stress_state': stress.get('stress_state', 'Insufficient signal'),
            'stress_valid': stress.get('stress_valid', False),
            'stress_trend': stress.get('stress_trend', 'insufficient'),
            'perfusion_score': perf.get('perfusion_score'),
            'perfusion_valid': perf.get('perfusion_valid', False),
            'perfusion_percent': perf.get('perfusion_percent', 0),
            'perfusion_trend': perf.get('perfusion_trend', 'insufficient'),
            'debug_fields': debug_fields,
        }

    def set_sampling_fps(self, fps: float) -> None:
        """Recreate the signal processor when the effective capture FPS changes."""
        fps = float(np.clip(fps, 5.0, 60.0))
        if self.signal_processor is None or abs(self.signal_processor.fps - fps) > 0.25:
            try:
                self.signal_processor = SignalProcessor(fps=fps)
                logger.info('SIGNAL_DEBUG effective_fps=%.2f band_high=%.2f', fps, self.signal_processor.bandpass_high)
            except ValueError as exc:
                logger.warning('SIGNAL_DEBUG fps=%.2f filter_init_failed=%s', fps, exc)
                self.signal_processor = SignalProcessor(fps=30.0)

    def _prepare_window_features(self, window_means: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
        """Build model input from a sliding window of RGB region means."""
        if window_means.ndim != 2 or window_means.shape[1] != 9:
            return None, {}

        cache_key = (int(window_means.shape[0]), float(window_means[-1, 0]), float(window_means[-1, 4]))
        if self._feature_cache_key == cache_key and self._feature_cache is not None:
            return self._feature_cache

        if self.signal_processor is None:
            fps = self.config.get('preprocessing.target_fps', 30)
            self.signal_processor = SignalProcessor(fps=fps)

        cleaned = clean_roi_temporal(window_means)
        green_signal, rppg_stats = prepare_rppg_trace(cleaned)

        b = cleaned[:, [0, 3, 6]].mean(axis=1)
        g = cleaned[:, [1, 4, 7]].mean(axis=1)
        r = cleaned[:, [2, 5, 8]].mean(axis=1)
        rgb = np.stack([r, g, b], axis=1)
        rgb = rgb / (np.mean(rgb, axis=0, keepdims=True) + 1e-8)

        xs = 3.0 * rgb[:, 0] - 2.0 * rgb[:, 1]
        ys = 1.5 * rgb[:, 0] + rgb[:, 1] - 1.5 * rgb[:, 2]
        alpha = np.std(xs) / (np.std(ys) + 1e-8)
        chrom_signal = xs - alpha * ys

        s1 = rgb[:, 1] - rgb[:, 2]
        s2 = rgb[:, 1] + rgb[:, 2] - 2.0 * rgb[:, 0]
        alpha2 = np.std(s1) / (np.std(s2) + 1e-8)
        pos_signal = s1 + alpha2 * s2

        fused_signal, algorithm_quality = self.signal_processor.fuse_signals(green_signal, chrom_signal, pos_signal)
        detrended = self.signal_processor.detrend_signal(fused_signal)
        filtered_signal = self.signal_processor.apply_butterworth_filter(detrended)
        filtered_signal = self.signal_processor.robust_normalize(filtered_signal)

        algorithm_quality = {**algorithm_quality, **rppg_stats}

        features = np.stack(
            [green_signal, chrom_signal, pos_signal, fused_signal, filtered_signal],
            axis=1,
        )
        features = _robust_normalize_features(features)
        model_input = np.expand_dims(features, 0)
        _tensor_stats('MODEL_INPUT_DEBUG', model_input)
        if LIVE_VERBOSE_LOG:
            logger.info('MODEL_SHAPE_DEBUG final_input_shape=%s', model_input.shape)
        result = (model_input, algorithm_quality)
        self._feature_cache_key = cache_key
        self._feature_cache = result
        return result

    def _predict_model(self, model_input: np.ndarray) -> Optional[float]:
        logger.info(
            'MODEL_DEBUG backend=%s loaded=%s params=%s input_shape=%s',
            self.model_backend,
            self.model is not None,
            self._model_param_count,
            getattr(model_input, 'shape', None),
        )
        _tensor_stats('MODEL_INPUT_DEBUG', model_input)
        if self.model_backend in ['torch', 'torchscript']:
            if torch is None or self.model is None:
                return None
            with torch.no_grad():
                if (
                    self._torch_input_buffer is None
                    or tuple(self._torch_input_buffer.shape) != tuple(model_input.shape)
                ):
                    self._torch_input_buffer = torch.empty(
                        model_input.shape,
                        dtype=torch.float32,
                        device=self.torch_device,
                    )
                self._torch_input_buffer.copy_(torch.from_numpy(model_input))
                output = self.model(self._torch_input_buffer)
                if isinstance(output, torch.Tensor):
                    prediction = float(output.detach().cpu().numpy().reshape(-1)[0])
                else:
                    prediction = float(np.asarray(output).reshape(-1)[0])
                if not np.isfinite(prediction):
                    logger.error('MODEL_OUTPUT_DEBUG non_finite prediction=%s', prediction)
                    return None
                logger.info('MODEL_OUTPUT_DEBUG raw_output=%.6f', prediction)
                logger.info('MODEL_BPM_DEBUG bpm=%.3f', prediction)
                return prediction

        if tf is None or self.model is None:
            return None
        prediction = float(self.model.predict(model_input, verbose=0)[0, 0])
        if not np.isfinite(prediction):
            logger.error('MODEL_OUTPUT_DEBUG non_finite prediction=%s', prediction)
            return None
        logger.info('MODEL_OUTPUT_DEBUG raw_output=%.6f', prediction)
        logger.info('MODEL_BPM_DEBUG bpm=%.3f', prediction)
        return prediction

    def _validate_prediction(
        self,
        ml_bpm: float,
        fft_bpm: float,
        fft_confidence: float,
        quality: float,
        face_stability: float,
        illumination_stability: float,
        signal_variance: float,
    ) -> Tuple[bool, str, float]:
        """Validate and score a single ML/FFT hybrid prediction."""
        thresholds = self.validation_thresholds
        if ml_bpm < thresholds['min_bpm'] or ml_bpm > thresholds['max_bpm']:
            return False, 'BPM outside physiological range', 0.0
        if quality < thresholds['min_quality']:
            return False, 'Low signal quality', 0.0
        if fft_confidence < thresholds['min_fft_confidence']:
            return False, 'No dominant pulse frequency', 0.0
        if face_stability < thresholds['min_face_stability']:
            return False, 'ROI unstable', 0.0
        if illumination_stability < thresholds['min_illumination']:
            return False, 'Low illumination', 0.0
        if signal_variance <= 1e-6:
            return False, 'Insufficient signal variance', 0.0

        ml_fft_diff = abs(ml_bpm - fft_bpm) if fft_bpm > 0 else float('inf')
        if thresholds.get('ml_fft_hard_reject') and ml_fft_diff >= thresholds['max_ml_fft_diff_reject']:
            logger.info(
                'VALIDATION_GATE_DEBUG reject=ML/FFT disagreement ml=%.2f fft=%.2f diff=%.2f',
                ml_bpm,
                fft_bpm,
                ml_fft_diff,
            )
            return False, 'ML/FFT disagreement too large', 0.0

        logger.info(
            'VALIDATION_GATE_DEBUG ml_bpm=%.2f fft_bpm=%.2f quality=%.3f fft_conf=%.3f '
            'variance=%.6f face_stability=%.3f illumination=%.3f ml_fft_diff=%.2f',
            ml_bpm,
            fft_bpm,
            quality,
            fft_confidence,
            signal_variance,
            face_stability,
            illumination_stability,
            ml_fft_diff if np.isfinite(ml_fft_diff) else -1.0,
        )

        if ml_fft_diff > thresholds['max_ml_fft_diff']:
            validation_reason = 'ML/FFT deviation elevated'
        else:
            validation_reason = 'Signal accepted'

        agreement_score = max(0.0, 1.0 - (ml_fft_diff / max(thresholds['max_ml_fft_diff'], 1.0)))
        fused_confidence = float(np.clip(0.45 * quality + 0.35 * fft_confidence + 0.20 * agreement_score, 0.0, 1.0))
        return True, validation_reason, fused_confidence

    def _smooth_bpm(self, bpm: float) -> float:
        """Smooth BPM using a rolling median and exponential moving average."""
        self.bpm_median_window.append(bpm)
        window_median = float(np.median(list(self.bpm_median_window)))
        if self.ema_bpm is None:
            self.ema_bpm = bpm
        else:
            self.ema_bpm = float(self.smoothing_alpha * bpm + (1.0 - self.smoothing_alpha) * self.ema_bpm)
        smoothed = float(np.clip(0.6 * self.ema_bpm + 0.4 * window_median, self.validation_thresholds['min_bpm'], self.validation_thresholds['max_bpm']))
        return smoothed


class WebcamMonitor:
    """Real-time webcam monitoring"""
    
    def __init__(self, model_path: str, camera_id: int = 0, fps: int = 30):
        self.inference_engine = InferenceEngine(model_path)
        self.cap = cv2.VideoCapture(camera_id)
        self.fps = fps
        self.running = False
        self.latest_bpm = None
        self.latest_confidence = None
        self.frame_count = 0
        
        logger.info(f"Webcam monitor initialized with camera {camera_id}")
    
    def run(self, max_frames: int = None):
        """Run webcam monitoring"""
        self.running = True
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Resize frame for processing
                frame = cv2.resize(frame, (640, 480))
                
                # Inference
                bpm, confidence, metadata = self.inference_engine.predict_bpm(frame)
                
                if metadata['valid_prediction']:
                    self.latest_bpm = bpm
                    self.latest_confidence = confidence
                    logger.info(f"Frame {self.frame_count}: BPM={bpm:.1f}, Confidence={confidence:.2f}")
                
                # Draw annotations
                self._draw_annotations(frame, bpm, confidence, metadata)
                
                # Display
                cv2.imshow('rPPG - BPM Monitor', frame)
                
                # Check for exit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                self.frame_count += 1
                
                if max_frames and self.frame_count >= max_frames:
                    break
        
        finally:
            self.stop()
    
    def _draw_annotations(self, frame, bpm, confidence, metadata):
        """Draw BPM and metadata on frame"""
        h, w = frame.shape[:2]
        
        # Draw background for text
        cv2.rectangle(frame, (10, 10), (400, 150), (0, 0, 0), -1)
        
        if metadata['valid_prediction'] and bpm is not None:
            text_color = (0, 255, 0)
            cv2.putText(frame, f"BPM: {bpm:.1f}", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, text_color, 2)
            cv2.putText(frame, f"Confidence: {confidence:.2f}", (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)
        else:
            cv2.putText(frame, "Processing...", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
        
        if metadata['face_detected']:
            status_color = (0, 255, 0)
            status_text = "Face: DETECTED"
        else:
            status_color = (0, 0, 255)
            status_text = "Face: NOT DETECTED"
        
        cv2.putText(frame, status_text, (20, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    
    def stop(self):
        """Stop monitoring"""
        self.running = False
        self.cap.release()
        cv2.destroyAllWindows()
        logger.info(f"Webcam monitoring stopped. Processed {self.frame_count} frames")
    
    def __del__(self):
        self.stop()


class VideoInference:
    """Inference on video file"""
    
    def __init__(self, model_path: str):
        self.inference_engine = InferenceEngine(model_path)
    
    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        save_predictions: bool = True
    ) -> Dict:
        """
        Process video file and generate predictions.
        
        Returns: {
            'predictions': list of (frame_idx, bpm, confidence),
            'mean_bpm': float,
            'std_bpm': float
        }
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        predictions = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Inference
            bpm, confidence, metadata = self.inference_engine.predict_bpm(frame)
            
            if metadata['valid_prediction']:
                predictions.append((frame_idx, bpm, confidence))
                logger.info(f"Frame {frame_idx}/{total_frames}: BPM={bpm:.1f}")
            
            # Write frame
            if writer:
                frame_copy = frame.copy()
                self.inference_engine._draw_annotations(frame_copy, bpm, confidence, metadata) if hasattr(self.inference_engine, '_draw_annotations') else None
                writer.write(frame_copy)
            
            frame_idx += 1
        
        cap.release()
        if writer:
            writer.release()
        
        # Compute statistics
        if predictions:
            bpms = np.array([p[1] for p in predictions])
            result = {
                'video_path': str(video_path),
                'predictions': predictions,
                'mean_bpm': float(np.mean(bpms)),
                'std_bpm': float(np.std(bpms)),
                'min_bpm': float(np.min(bpms)),
                'max_bpm': float(np.max(bpms))
            }
        else:
            result = {
                'video_path': str(video_path),
                'predictions': [],
                'error': 'No valid predictions'
            }
        
        logger.info(f"Video processing completed: {video_path}")
        return result
