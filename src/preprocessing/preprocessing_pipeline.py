"""Complete preprocessing pipeline"""
import numpy as np
import cv2
from scipy import signal
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
from src.preprocessing.face_detector import FaceDetector
from src.preprocessing.video_processor import VideoProcessor
from src.signal_processing.signal_processor import SignalProcessor
from src.config_loader import config
from src.logger import get_logger

logger = get_logger(__name__)


class PreprocessingPipeline:
    """Complete preprocessing pipeline from video to processed signals"""
    
    def __init__(self):
        self.config = config
        self.window_size = config.get('preprocessing.window_size', 300)
        self.step_size = config.get('preprocessing.step_size', 50)
        self.min_quality = float(config.get('preprocessing.min_quality', 0.25))
        self.min_confidence = float(config.get('preprocessing.min_confidence', 0.35))
        self.min_frame_quality = float(config.get('preprocessing.min_frame_quality', 0.20))
        self.max_motion_score = float(config.get('preprocessing.max_motion_score', 0.28))
        self.face_detector = FaceDetector()
        self.signal_processor = None
        self.processed_cache = {}

    @staticmethod
    def _parse_ground_truth(gt_path: Path) -> Dict[str, np.ndarray]:
        """Parse UBFC ground truth into BVP, BPM, and time series."""
        text = gt_path.read_text(encoding='utf-8', errors='ignore').strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        parsed = []
        for line in lines:
            values = np.fromstring(line.replace(',', ' '), sep=' ', dtype=np.float32)
            if values.size:
                parsed.append(values)
        if not parsed:
            raise ValueError(f"ground truth file is empty: {gt_path}")
        if len(parsed) >= 3 and parsed[1].size > 5:
            return {'bvp': parsed[0], 'bpm': parsed[1], 'time': parsed[2]}
        bpm = np.concatenate(parsed).astype(np.float32)
        return {'bvp': np.array([], dtype=np.float32), 'bpm': bpm, 'time': np.arange(bpm.size, dtype=np.float32)}

    @staticmethod
    def _normalize_roi(roi: np.ndarray) -> np.ndarray:
        """Normalize illumination while keeping the original RGB structure."""
        roi = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)
        roi_ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        roi_ycrcb[:, :, 0] = cv2.equalizeHist(roi_ycrcb[:, :, 0])
        return cv2.cvtColor(roi_ycrcb, cv2.COLOR_YCrCb2BGR)

    @staticmethod
    def _roi_weight(roi: np.ndarray) -> float:
        """Estimate a quality weight for a cropped ROI."""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        contrast = float(gray.std())
        exposure = 1.0 - min(abs(float(gray.mean()) - 127.5) / 127.5, 1.0)
        return float(np.clip(0.45 * np.tanh(sharpness / 120.0) + 0.35 * np.tanh(contrast / 60.0) + 0.20 * exposure, 0.05, 1.0))

    @staticmethod
    def _window_label(ground_truth: Dict[str, np.ndarray], start_idx: int, end_idx: int, total_frames: int) -> float:
        """Align a window with the nearest BPM segment using timestamps when available."""
        bpm = np.asarray(ground_truth.get('bpm', np.array([], dtype=np.float32)), dtype=np.float32)
        if bpm.size == 0:
            return float('nan')
        bpm = bpm[np.isfinite(bpm)]
        if bpm.size == 0:
            return float('nan')
        if bpm.size >= 7:
            win = min(11, bpm.size if bpm.size % 2 == 1 else bpm.size - 1)
            if win >= 5:
                bpm = signal.savgol_filter(bpm, win, 2).astype(np.float32)
        frame_positions = np.linspace(0.0, 1.0, bpm.size)
        center = ((start_idx + end_idx) / 2.0) / max(total_frames - 1, 1)
        span = max((end_idx - start_idx) / max(total_frames - 1, 1), 1.0 / bpm.size)
        lo = max(0.0, center - span / 2.0)
        hi = min(1.0, center + span / 2.0)
        sample_points = np.linspace(lo, hi, num=max(5, min(15, end_idx - start_idx)))
        aligned = np.interp(sample_points, frame_positions, bpm)
        return float(np.mean(aligned))
    
    def process_video(
        self,
        video_path: str,
        ground_truth: Optional[Dict[str, np.ndarray]] = None,
        ground_truth_bpm: Optional[float] = None
    ) -> Dict:
        """
        Process complete video and extract training samples.
        
        Returns: {
            'video_path': str,
            'total_frames': int,
            'fps': float,
            'samples': [
                {
                    'roi_sequence': ndarray (T, H, W, 3),
                    'green_signal': ndarray (T,),
                    'chrom_signal': ndarray (T,),
                    'pos_signal': ndarray (T,),
                    'filtered_signal': ndarray (T,),
                    'bpm': float,
                    'quality': float,
                    'frame_indices': list
                }
            ]
        }
        """
        try:
            # Open video
            video_proc = VideoProcessor(video_path)
            fps = video_proc.get_fps()
            total_frames = video_proc.get_total_frames()
            
            # Initialize signal processor
            self.signal_processor = SignalProcessor(fps=fps)
            if ground_truth is None and ground_truth_bpm is not None:
                ground_truth = {'bpm': np.array([ground_truth_bpm], dtype=np.float32), 'time': np.array([0.0], dtype=np.float32)}
            
            logger.info(f"Processing video: {video_path} ({total_frames} frames @ {fps} FPS)")
            
            # Read all frames and build temporally stable fused ROIs.
            fused_frames: List[np.ndarray] = []
            frame_quality: List[float] = []
            frame_idx = 0
            previous_frame: Optional[np.ndarray] = None
            detected_frames = 0
            for ret, frame in video_proc.read_frames():
                if not ret:
                    break
                
                # Detect face
                landmarks = self.face_detector.detect_face(frame)
                fused_frame = None
                roi_weights: List[float] = []

                if landmarks is not None:
                    forehead_roi, _, _ = self.face_detector.extract_roi_forehead(frame, landmarks)
                    left_roi, _, _, right_roi, _, _ = self.face_detector.extract_roi_cheeks(frame, landmarks)
                    rois = [roi for roi in [forehead_roi, left_roi, right_roi] if roi is not None and roi.size > 0]

                    if rois:
                        normalized_rois = [self._normalize_roi(roi) for roi in rois]
                        roi_weights = [self._roi_weight(roi) for roi in normalized_rois]
                        roi_weights_arr = np.asarray(roi_weights, dtype=np.float32)
                        roi_weights_arr /= float(np.sum(roi_weights_arr) + 1e-8)
                        fused = np.zeros((64, 64, 3), dtype=np.float32)
                        for roi, weight in zip(normalized_rois, roi_weights_arr):
                            fused += roi.astype(np.float32) * float(weight)
                        fused_frame = np.clip(fused, 0, 255).astype(np.uint8)

                        if previous_frame is not None:
                            motion_score = float(np.mean(np.abs(fused_frame.astype(np.float32) - previous_frame.astype(np.float32))) / 255.0)
                            if motion_score > self.max_motion_score:
                                fused_frame = cv2.addWeighted(previous_frame, 0.75, fused_frame, 0.25, 0)
                            current_quality = float(np.clip(np.mean(roi_weights_arr) * (1.0 - min(motion_score, 1.0)), 0.0, 1.0))
                        else:
                            current_quality = float(np.clip(np.mean(roi_weights_arr), 0.0, 1.0))
                        detected_frames += 1
                    else:
                        logger.warning(f"No usable ROI detected in frame {frame_idx}")

                if fused_frame is None:
                    fused_frame = previous_frame.copy() if previous_frame is not None else np.zeros((64, 64, 3), dtype=np.uint8)
                    current_quality = 0.0

                previous_frame = fused_frame
                fused_frames.append(fused_frame)
                frame_quality.append(float(current_quality))
                
                frame_idx += 1
            
            if len(fused_frames) < self.window_size:
                logger.warning(f"Video too short ({len(fused_frames)} frames < {self.window_size})")
                return {'video_path': str(video_path), 'samples': []}
            
            video_proc.close()
            
            # Extract ROI sequences with sliding windows
            samples = []
            roi_sequence = np.asarray(fused_frames, dtype=np.uint8)
            quality_series = np.asarray(frame_quality, dtype=np.float32)
            for start_idx in range(0, len(roi_sequence) - self.window_size + 1, self.step_size):
                end_idx = start_idx + self.window_size
                window_quality = float(np.mean(quality_series[start_idx:end_idx]))
                motion_score = float(np.mean(np.abs(np.diff(roi_sequence[start_idx:end_idx].astype(np.float32), axis=0))) / 255.0)
                if window_quality < self.min_frame_quality or motion_score > self.max_motion_score:
                    continue

                window_rois = roi_sequence[start_idx:end_idx]

                # Extract signals
                green_signal = self.signal_processor.extract_green_channel(window_rois)
                chrom_signal = self.signal_processor.chrom_algorithm(window_rois)
                pos_signal = self.signal_processor.pos_algorithm(window_rois)

                fused_signal, algorithm_quality = self.signal_processor.fuse_signals(green_signal, chrom_signal, pos_signal)
                detrended = self.signal_processor.detrend_signal(fused_signal)
                filtered = self.signal_processor.apply_butterworth_filter(detrended)
                filtered = self.signal_processor.robust_normalize(filtered)

                # Estimate BPM
                estimated_bpm, confidence, _ = self.signal_processor.estimate_heart_rate_from_fft(filtered)
                spectral_quality = self.signal_processor.compute_signal_quality(filtered)
                quality = float(np.clip(0.40 * window_quality + 0.35 * spectral_quality + 0.25 * confidence, 0.0, 1.0))
                if quality < self.min_quality or confidence < self.min_confidence:
                    continue

                if ground_truth is not None:
                    ground_truth_bpm = self._window_label(ground_truth, start_idx, end_idx, total_frames or len(roi_sequence))
                else:
                    ground_truth_bpm = None

                if ground_truth is not None and not np.isfinite(ground_truth_bpm):
                    continue

                sample_weight = float(np.clip(0.25 + 0.75 * quality, 0.25, 1.0))
                
                sample = {
                    'roi_sequence': window_rois,
                    'green_signal': green_signal,
                    'chrom_signal': chrom_signal,
                    'pos_signal': pos_signal,
                    'fused_signal': fused_signal,
                    'detrended_signal': detrended,
                    'filtered_signal': filtered,
                    'estimated_bpm': float(estimated_bpm),
                    'ground_truth_bpm': float(ground_truth_bpm) if ground_truth_bpm is not None and np.isfinite(ground_truth_bpm) else None,
                    'confidence': float(confidence),
                    'quality': float(quality),
                    'sample_weight': sample_weight,
                    'motion_score': float(motion_score),
                    'algorithm_quality': algorithm_quality,
                    'frame_indices': list(range(start_idx, end_idx)),
                    'start_frame': start_idx,
                    'end_frame': end_idx
                }
                
                samples.append(sample)
            
            result = {
                'video_path': str(video_path),
                'total_frames': total_frames,
                'fps': float(fps),
                'valid_frames': int(detected_frames),
                'roi_detection_success_rate': float(detected_frames / max(total_frames, 1)),
                'samples': samples,
                'num_samples': len(samples)
            }
            
            logger.info(f"Extracted {len(samples)} samples from video")
            return result
        
        except Exception as e:
            logger.error(f"Error processing video {video_path}: {e}")
            return {'video_path': str(video_path), 'samples': [], 'error': str(e)}
    
    def process_dataset(self, dataset_path: str) -> Dict:
        """
        Process complete UBFC dataset.
        
        Dataset structure:
        dataset/UBFC/subject1/vid.avi, ground_truth.txt
        """
        dataset_path = Path(dataset_path)
        all_results = {}
        
        subject_dirs = sorted([d for d in dataset_path.iterdir() if d.is_dir()])
        
        for subject_dir in subject_dirs:
            subject_name = subject_dir.name
            logger.info(f"\nProcessing {subject_name}...")
            
            video_path = subject_dir / "vid.avi"
            gt_path = subject_dir / "ground_truth.txt"
            
            if not video_path.exists():
                logger.warning(f"Video not found: {video_path}")
                continue
            
            # Read ground truth
            ground_truth = None
            if gt_path.exists():
                try:
                    ground_truth = self._parse_ground_truth(gt_path)
                except Exception as e:
                    logger.warning(f"Error reading ground truth: {e}")
            
            # Process video
            result = self.process_video(str(video_path), ground_truth)
            all_results[subject_name] = result
        
        return all_results
    
    def save_processed_data(self, results: Dict, output_path: str):
        """Save processed data efficiently"""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for subject_name, result in results.items():
            subject_output = output_path / subject_name
            subject_output.mkdir(parents=True, exist_ok=True)
            
            # Save metadata
            metadata = {
                'video_path': result['video_path'],
                'total_frames': result['total_frames'],
                'fps': result['fps'],
                'valid_frames': result['valid_frames'],
                'num_samples': result['num_samples'],
                'mean_quality': float(np.mean([s['quality'] for s in result['samples']])) if result['samples'] else 0.0,
                'mean_sample_weight': float(np.mean([s['sample_weight'] for s in result['samples']])) if result['samples'] else 0.0
            }
            
            with open(subject_output / 'metadata.json', 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Save samples
            for idx, sample in enumerate(result['samples']):
                sample_data = {
                    'estimated_bpm': sample['estimated_bpm'],
                    'ground_truth_bpm': sample['ground_truth_bpm'],
                    'confidence': sample['confidence'],
                    'quality': sample['quality'],
                    'sample_weight': sample['sample_weight'],
                    'motion_score': sample['motion_score'],
                    'frame_indices': sample['frame_indices'],
                    'start_frame': sample['start_frame'],
                    'end_frame': sample['end_frame']
                }
                
                np.savez_compressed(
                    subject_output / f'sample_{idx:04d}.npz',
                    roi_sequence=sample['roi_sequence'],
                    green_signal=sample['green_signal'],
                    chrom_signal=sample['chrom_signal'],
                    pos_signal=sample['pos_signal'],
                    fused_signal=sample['fused_signal'],
                    detrended_signal=sample['detrended_signal'],
                    filtered_signal=sample['filtered_signal'],
                    **sample_data
                )
            
            logger.info(f"Saved {len(result['samples'])} samples for {subject_name}")
