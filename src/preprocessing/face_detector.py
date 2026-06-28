"""Face detection and ROI extraction using MediaPipe"""
import os
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List
from src.logger import get_logger

try:
    from mediapipe.solutions import face_mesh as mp_face_mesh
except ImportError:
    try:
        from mediapipe.python.solutions import face_mesh as mp_face_mesh
    except ImportError:
        mp_face_mesh = None

logger = get_logger(__name__)
LIVE_DEBUG_SAVE = os.getenv('VITALSENSE_DEBUG', '0') == '1'
FACE_DETECT_INTERVAL = int(os.getenv('VITALSENSE_FACE_INTERVAL', '5'))


class FaceDetector:
    """Face detection and ROI extraction"""
    
    def __init__(self, model_selection: int = 1, min_detection_confidence: float = 0.7):
        self.face_mesh = None
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.dnn_net = None
        self.dnn_model_source = None

        if mp_face_mesh is not None:
            self.face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=0.5
            )
        self._load_dnn_detector()
        self.logger = get_logger(__name__)
        self._tracked_landmarks: Optional[np.ndarray] = None
        self._tracked_confidence: float = 0.0
        self._tracked_method: str = 'none'
        self._track_misses: int = 0
        self._landmark_ema: Optional[np.ndarray] = None
        self._landmark_ema_alpha: float = 0.58

    def _load_dnn_detector(self):
        """Load an optional OpenCV DNN face detector if model files are available."""
        candidates = [
            Path(cv2.data.haarcascades) / 'deploy.prototxt',
            Path(cv2.data.haarcascades) / 'res10_300x300_ssd_iter_140000_fp16.caffemodel',
            Path(__file__).resolve().parents[2] / 'models' / 'deploy.prototxt',
            Path(__file__).resolve().parents[2] / 'models' / 'res10_300x300_ssd_iter_140000_fp16.caffemodel',
        ]
        proto = next((p for p in candidates if p.name == 'deploy.prototxt' and p.exists()), None)
        model = next((p for p in candidates if p.name.endswith('.caffemodel') and p.exists()), None)
        if proto is not None and model is not None:
            try:
                self.dnn_net = cv2.dnn.readNetFromCaffe(str(proto), str(model))
                self.dnn_model_source = 'opencv_dnn'
                self.logger.info(f'DNN face detector loaded from {proto} and {model}')
            except Exception as e:
                self.logger.warning(f'Unable to initialize DNN face detector: {e}')
                self.dnn_net = None
                self.dnn_model_source = None

    def _gamma_correct(self, frame: np.ndarray, gamma: float) -> np.ndarray:
        """Apply gamma correction to brighten or darken the image."""
        inv_gamma = 1.0 / max(gamma, 1e-6)
        table = np.array([(i / 255.0) ** inv_gamma * 255.0 for i in np.arange(256)], dtype=np.uint8)
        return cv2.LUT(frame, table)

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Normalize lighting and contrast before face detection."""
        if frame is None or frame.size == 0:
            return frame

        image = frame.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray)) if gray.size else 128.0

        # contrast-limited adaptive histogram equalization
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # gamma correction based on scene brightness
        if mean_brightness < 90:
            gamma = 0.7
        elif mean_brightness < 140:
            gamma = 0.9
        else:
            gamma = 1.1
        image = self._gamma_correct(image, gamma)

        # normalize intensity across channels
        image = cv2.normalize(image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        return image

    def _detect_face_dnn(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """Detect a face using DNN-based model if available."""
        if self.dnn_net is None or frame is None or frame.size == 0:
            return None, 0.0
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0), False, False)
        self.dnn_net.setInput(blob)
        detections = self.dnn_net.forward()
        best_score = 0.0
        best_box = None
        if detections is None:
            return None, 0.0
        for i in range(detections.shape[2]):
            score = float(detections[0, 0, i, 2])
            if score <= 0.45:
                continue
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            area = (x2 - x1) * (y2 - y1)
            if score > best_score and area > 1000:
                best_score = score
                best_box = np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)
        return best_box, float(np.clip(best_score, 0.0, 1.0))

    def _adaptive_min_face_size(self, frame: np.ndarray) -> Tuple[int, int]:
        """Scale Haar minSize for small webcam frames (e.g. 320x240)."""
        h, w = frame.shape[:2]
        side = max(24, min(w, h) // 5)
        return (side, side)

    def _detect_face_box(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect a face bounding box for the fallback ROI path."""
        if self.face_cascade is None or frame is None or frame.size == 0:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        min_size = self._adaptive_min_face_size(frame)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=min_size,
        )
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        return np.array([x, y, w, h], dtype=np.float32)

    def _detect_mediapipe(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """Run MediaPipe on a BGR frame and return normalized landmarks."""
        if self.face_mesh is None or frame is None or frame.size == 0:
            return None, 0.0
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        if results and results.multi_face_landmarks and len(results.multi_face_landmarks) > 0:
            landmarks = results.multi_face_landmarks[0]
            landmark_array = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
            return landmark_array, 0.98
        return None, 0.0

    def _attempt_detection(self, frame: np.ndarray, label: str) -> Tuple[Optional[np.ndarray], float, str]:
        """Try MediaPipe, Haar, then DNN on a single frame variant."""
        landmarks, confidence = self._detect_mediapipe(frame)
        if landmarks is not None:
            face_box = self._face_box_from_landmarks(frame, landmarks)
            self._save_face_overlay(frame, face_box, f'mediapipe_{label}', confidence)
            logger.info(f'FACE_DETECTOR[{label}]: mediapipe landmarks={landmarks.shape[0]}')
            return landmarks, confidence, 'mediapipe'

        box = self._detect_face_box(frame)
        if box is not None:
            self._save_face_overlay(frame, box, f'haar_{label}', 0.65)
            if LIVE_DEBUG_SAVE:
                logger.info(f'FACE_DETECTOR[{label}]: haar box={box.tolist()}')
            return box, 0.65, 'haar'

        dnn_box, dnn_confidence = self._detect_face_dnn(frame)
        if dnn_box is not None:
            self._save_face_overlay(frame, dnn_box, f'dnn_{label}', dnn_confidence)
            logger.info(f'FACE_DETECTOR[{label}]: dnn box={dnn_box.tolist()} conf={dnn_confidence:.2f}')
            return dnn_box, dnn_confidence, 'dnn'

        return None, 0.0, 'none'

    def _save_face_overlay(self, frame: np.ndarray, box: Optional[np.ndarray], method: str, confidence: float):
        """Save the latest face overlay for debugging."""
        if not LIVE_DEBUG_SAVE:
            return
        try:
            face_dir = Path('debug_output') / 'faces'
            face_dir.mkdir(parents=True, exist_ok=True)
            annotated = frame.copy() if frame is not None else None
            if annotated is None or annotated.size == 0:
                return
            if box is not None and len(box) == 4:
                x, y, w, h = [int(v) for v in box]
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(annotated, f"{method} {confidence:.2f}", (x, max(y - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            else:
                cv2.putText(annotated, f"No face detected ({method})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            out_path = face_dir / 'latest_face_overlay.jpg'
            cv2.imwrite(str(out_path), annotated)
            logger.info(f'FACE_OVERLAY_SAVED method={method} confidence={confidence:.2f} path={out_path}')
        except Exception as e:
            logger.error(f'FACE_OVERLAY_SAVE_ERROR {e}')

    def _face_box_from_landmarks(self, frame: np.ndarray, landmarks: np.ndarray) -> Optional[np.ndarray]:
        if landmarks is None:
            return None
        h, w = frame.shape[:2]
        if landmarks.ndim == 1 and landmarks.size == 4:
            x, y, bw, bh = [int(v) for v in landmarks.tolist()]
            x_min = max(0, x)
            y_min = max(0, y)
            x_max = min(w, x + bw)
            y_max = min(h, y + bh)
            if x_max <= x_min or y_max <= y_min:
                return None
            return np.array([x_min, y_min, x_max - x_min, y_max - y_min], dtype=np.int32)

        points = landmarks[:, :2] * np.array([w, h])
        x_min, y_min = points.min(axis=0).astype(int)
        x_max, y_max = points.max(axis=0).astype(int)
        pad_w = int((x_max - x_min) * 0.10)
        pad_h = int((y_max - y_min) * 0.15)
        x_min = max(0, x_min - pad_w)
        y_min = max(0, y_min - pad_h)
        x_max = min(w, x_max + pad_w)
        y_max = min(h, y_max + pad_h)
        if x_max <= x_min or y_max <= y_min:
            return None
        return np.array([x_min, y_min, x_max - x_min, y_max - y_min], dtype=np.int32)
    
    def detect_face(self, frame: np.ndarray, frame_index: int = 0) -> Optional[np.ndarray]:
        """Detect face landmarks or bounding box only."""
        landmarks, _, _ = self.detect_face_with_metadata(frame, frame_index=frame_index)
        return landmarks

    def reset_track(self) -> None:
        self._tracked_landmarks = None
        self._tracked_confidence = 0.0
        self._tracked_method = 'none'
        self._track_misses = 0
        self._landmark_ema = None

    def _smooth_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """EMA-smooth landmark coordinates to reduce forehead/cheek ROI jitter."""
        lm = np.asarray(landmarks, dtype=np.float32)
        if self._landmark_ema is None or self._landmark_ema.shape != lm.shape:
            self._landmark_ema = lm.copy()
            return lm
        smoothed = (
            self._landmark_ema_alpha * lm + (1.0 - self._landmark_ema_alpha) * self._landmark_ema
        ).astype(np.float32)
        self._landmark_ema = smoothed.copy()
        return smoothed

    def detect_face_with_metadata(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        force_detect: bool = False,
    ) -> Tuple[Optional[np.ndarray], float, str]:
        """
        Detect face landmarks or bounding box and return confidence and method.
        Tries the raw frame first (best for live 320x240 webcam), then lightly preprocessed.
        Reuses tracked landmarks between full detections for speed.
        Returns: (landmarks_or_box, confidence, method)
        """
        try:
            if frame is None or frame.size == 0:
                return None, 0.0, 'none'

            use_tracker = (
                not force_detect
                and self._tracked_landmarks is not None
                and self._track_misses < 12
                and (frame_index % FACE_DETECT_INTERVAL) != 0
            )
            if use_tracker:
                return self._tracked_landmarks, self._tracked_confidence, f'{self._tracked_method}_track'

            landmarks, confidence, method = self._attempt_detection(frame, 'raw')
            if landmarks is not None:
                landmarks = self._smooth_landmarks(landmarks)
                self._tracked_landmarks = landmarks
                self._tracked_confidence = confidence
                self._tracked_method = method
                self._track_misses = 0
                return landmarks, confidence, method

            processed = self._preprocess_frame(frame)
            landmarks, confidence, method = self._attempt_detection(processed, 'enhanced')
            if landmarks is not None:
                landmarks = self._smooth_landmarks(landmarks)
                self._tracked_landmarks = landmarks
                self._tracked_confidence = confidence
                self._tracked_method = method
                self._track_misses = 0
                return landmarks, confidence, method

            self._track_misses += 1
            if self._tracked_landmarks is not None and self._track_misses < 4:
                return self._tracked_landmarks, self._tracked_confidence * 0.9, f'{self._tracked_method}_track_miss'

            logger.info('FACE_DETECTOR: no detector succeeded on raw or enhanced frame')
            self._tracked_landmarks = None
            self._save_face_overlay(frame, None, 'none', 0.0)
            return None, 0.0, 'none'
        except Exception as e:
            logger.error(f'FACE_DETECTOR error: {e}')
            self._save_face_overlay(frame, None, 'error', 0.0)
            return None, 0.0, 'error'
    
    def extract_roi_forehead(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        roi_size: int = 50,
    ) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int], str]:
        """
        Extract forehead ROI from frame based on face landmarks or detected face box.
        Returns ROI, box, and status ('valid'|'fallback'|'missing').
        """
        h, w = frame.shape[:2]
        face_box = self._face_box_from_landmarks(frame, landmarks)
        if face_box is None:
            return None, (0, 0, 0, 0), 'missing'

        x, y, bw, bh = [int(v) for v in face_box.tolist()]
        fx = x + int(bw * 0.18)
        fy = y + int(bh * 0.08)
        fw = max(1, int(bw * 0.64))
        fh = max(1, int(bh * 0.18))
        x2 = min(w, fx + fw)
        y2 = min(h, fy + fh)
        if x2 <= fx or y2 <= fy or fw * fh < 0.02 * bw * bh:
            fx = x + int(bw * 0.05)
            fy = y
            fw = max(1, int(bw * 0.9))
            fh = max(1, int(bh * 0.35))
            x2 = min(w, fx + fw)
            y2 = min(h, fy + fh)
            if x2 <= fx or y2 <= fy:
                return None, (0, 0, 0, 0), 'missing'
            roi = frame[fy:y2, fx:x2]
            return (roi if roi.size > 0 else None), (fx, fy, x2 - fx, y2 - fy), 'fallback'

        roi = frame[fy:y2, fx:x2]
        return (roi if roi.size > 0 else None), (fx, fy, x2 - fx, y2 - fy), 'valid'
    
    def extract_roi_cheeks(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int], str, Optional[np.ndarray], Tuple[int, int, int, int], str]:
        """
        Extract left and right cheek ROIs and their bounding boxes from facial landmarks or detected face box.
        Returns ROI, box, and status for each cheek.
        """
        h, w = frame.shape[:2]
        face_box = self._face_box_from_landmarks(frame, landmarks)
        if face_box is None:
            return None, (0, 0, 0, 0), 'missing', None, (0, 0, 0, 0), 'missing'

        x, y, bw, bh = [int(v) for v in face_box.tolist()]
        cheek_y1 = y + int(bh * 0.30)
        cheek_h = max(1, int(bh * 0.22))
        left_x1 = x + int(bw * 0.08)
        left_x2 = min(w, x + int(bw * 0.42))
        right_x1 = x + int(bw * 0.58)
        right_x2 = min(w, x + int(bw * 0.92))
        y2 = min(h, cheek_y1 + cheek_h)

        left_roi = frame[cheek_y1:y2, left_x1:left_x2]
        right_roi = frame[cheek_y1:y2, right_x1:right_x2]

        left_valid = left_roi.size > 0
        right_valid = right_roi.size > 0
        left_box = (left_x1, cheek_y1, max(0, left_x2 - left_x1), max(0, y2 - cheek_y1))
        right_box = (right_x1, cheek_y1, max(0, right_x2 - right_x1), max(0, y2 - cheek_y1))

        if left_valid and right_valid:
            return left_roi, left_box, 'valid', right_roi, right_box, 'valid'

        center_x = x + int(bw * 0.20)
        center_w = max(1, int(bw * 0.6))
        center_y = y + int(bh * 0.25)
        center_h = max(1, int(bh * 0.30))
        center_x2 = min(w, center_x + center_w)
        center_y2 = min(h, center_y + center_h)
        if center_x2 <= center_x or center_y2 <= center_y:
            return None, (0, 0, 0, 0), 'missing', None, (0, 0, 0, 0), 'missing'

        center_roi = frame[center_y:center_y2, center_x:center_x2]
        if center_roi.size == 0:
            return None, (0, 0, 0, 0), 'missing', None, (0, 0, 0, 0), 'missing'

        center_box = (center_x, center_y, center_x2 - center_x, center_y2 - center_y)

        if not left_valid:
            left_roi = center_roi
            left_box = center_box
        if not right_valid:
            right_roi = center_roi
            right_box = center_box

        left_status = 'valid' if left_valid else 'fallback'
        right_status = 'valid' if right_valid else 'fallback'
        return left_roi, left_box, left_status, right_roi, right_box, right_status
    
    def __del__(self):
        """Cleanup MediaPipe resources"""
        if hasattr(self, 'face_mesh'):
            if self.face_mesh is not None:
                self.face_mesh.close()
