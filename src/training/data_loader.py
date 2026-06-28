"""Data loading and preprocessing for training"""
import tensorflow as tf
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import json
from src.config_loader import config
from src.logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """Load processed data and create tf.data pipelines"""
    
    def __init__(self, processed_data_path: str):
        self.processed_data_path = Path(processed_data_path)
        self.samples = []
        self.metadata = {}
        self._load_all_samples()
    
    def _load_all_samples(self):
        """Load all processed samples"""
        subject_dirs = sorted([d for d in self.processed_data_path.iterdir() if d.is_dir()])
        
        for subject_dir in subject_dirs:
            subject_name = subject_dir.name
            
            # Load metadata
            metadata_path = subject_dir / 'metadata.json'
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.metadata[subject_name] = json.load(f)
            
            # Load samples
            sample_files = sorted(subject_dir.glob('sample_*.npz'))
            
            for sample_file in sample_files:
                try:
                    data = np.load(sample_file)
                    
                    sample_info = {
                        'roi_sequence': data['roi_sequence'],
                        'green_signal': data['green_signal'],
                        'chrom_signal': data['chrom_signal'],
                        'pos_signal': data['pos_signal'],
                        'fused_signal': data['fused_signal'],
                        'filtered_signal': data['filtered_signal'],
                        'estimated_bpm': float(data['estimated_bpm']),
                        'ground_truth_bpm': float(data['ground_truth_bpm']) if data['ground_truth_bpm'] > 0 else None,
                        'quality': float(data['quality']),
                        'sample_weight': float(data['sample_weight']) if 'sample_weight' in data else float(np.clip(0.25 + 0.75 * float(data['quality']), 0.25, 1.0)),
                        'confidence': float(data['confidence']),
                        'subject': subject_name
                    }
                    
                    self.samples.append(sample_info)
                except Exception as e:
                    logger.warning(f"Error loading {sample_file}: {e}")
        
        logger.info(f"Loaded {len(self.samples)} samples from {len(self.metadata)} subjects")
    
    def filter_by_quality(self, min_quality: float = 0.3) -> 'DataLoader':
        """Filter samples by minimum quality score"""
        original_count = len(self.samples)
        self.samples = [s for s in self.samples if s['quality'] >= min_quality and s.get('confidence', 0.0) >= 0.1]
        logger.info(f"Filtered samples: {original_count} -> {len(self.samples)} (quality >= {min_quality})")
        return self
    
    def filter_by_ground_truth(self) -> 'DataLoader':
        """Keep only samples with ground truth labels"""
        original_count = len(self.samples)
        self.samples = [s for s in self.samples if s['ground_truth_bpm'] is not None]
        logger.info(f"Filtered samples: {original_count} -> {len(self.samples)} (with ground truth)")
        return self
    
    def split_dataset(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42
    ) -> Tuple[List, List, List]:
        """Split dataset into train/val/test"""
        np.random.seed(seed)
        
        indices = np.arange(len(self.samples))
        np.random.shuffle(indices)
        
        train_size = int(len(self.samples) * train_ratio)
        val_size = int(len(self.samples) * val_ratio)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        train_samples = [self.samples[i] for i in train_indices]
        val_samples = [self.samples[i] for i in val_indices]
        test_samples = [self.samples[i] for i in test_indices]
        
        logger.info(f"Dataset split: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")
        
        return train_samples, val_samples, test_samples
    
    def split_by_subject(self) -> Tuple[List, List, List]:
        """Split by subject (better for generalization testing)"""
        subjects = sorted({sample['subject'] for sample in self.samples})
        rng = np.random.default_rng(42)
        rng.shuffle(subjects)
        
        train_size = int(len(subjects) * 0.8)
        val_size = int(len(subjects) * 0.1)
        
        train_subjects = subjects[:train_size]
        val_subjects = subjects[train_size:train_size + val_size]
        test_subjects = subjects[train_size + val_size:]
        
        train_samples = [s for s in self.samples if s['subject'] in train_subjects]
        val_samples = [s for s in self.samples if s['subject'] in val_subjects]
        test_samples = [s for s in self.samples if s['subject'] in test_subjects]
        
        logger.info(f"Subject-based split: train={len(train_subjects)} subjects, "
                   f"val={len(val_subjects)}, test={len(test_subjects)}")
        
        return train_samples, val_samples, test_samples


class DataGenerator:
    """Create tf.data pipeline with augmentation"""
    
    def __init__(self, batch_size: int = 32, augment: bool = False, augment_intensity: float = 0.1):
        self.batch_size = batch_size
        self.augment = augment
        self.augment_intensity = augment_intensity
    
    def augment_sample(self, roi_sequence: np.ndarray, bpm: float) -> Tuple[np.ndarray, float]:
        """Apply data augmentation"""
        if not self.augment:
            return roi_sequence, bpm
        
        # Gaussian noise
        noise = np.random.normal(0, self.augment_intensity, roi_sequence.shape)
        roi_sequence = np.clip(roi_sequence + noise, 0, 255)
        
        # Random brightness
        brightness_factor = np.random.uniform(1 - self.augment_intensity, 1 + self.augment_intensity)
        roi_sequence = np.clip(roi_sequence * brightness_factor, 0, 255)
        
        # Small temporal shift (max 2 frames)
        shift = np.random.randint(-2, 3)
        if shift > 0:
            roi_sequence = np.concatenate([np.zeros((shift, *roi_sequence.shape[1:])), roi_sequence[:-shift]])
        elif shift < 0:
            roi_sequence = np.concatenate([roi_sequence[-shift:], np.zeros((-shift, *roi_sequence.shape[1:]))])
        
        return roi_sequence, bpm
    
    def create_dataset(
        self,
        samples: List[Dict],
        use_cached_signals: bool = True,
        shuffle: bool = True,
        cache: bool = True
    ) -> tf.data.Dataset:
        """Create tf.data Dataset from samples"""
        
        def generator():
            """Python generator for dataset"""
            for sample in samples:
                roi_sequence = sample['roi_sequence'].astype(np.float32) / 255.0
                bpm = float(sample['ground_truth_bpm'] if sample['ground_truth_bpm'] is not None else sample['estimated_bpm'])
                weight = float(sample.get('sample_weight', np.clip(0.25 + 0.75 * sample.get('quality', 0.0), 0.25, 1.0)))
                
                roi_sequence, bpm = self.augment_sample(roi_sequence, bpm)
                
                yield roi_sequence.astype(np.float32), np.array([bpm], dtype=np.float32), np.array([weight], dtype=np.float32)
        
        dataset = tf.data.Dataset.from_generator(
            generator,
            output_signature=(
                tf.TensorSpec(shape=(300, 64, 64, 3), dtype=tf.float32),
                tf.TensorSpec(shape=(1,), dtype=tf.float32)
                ,tf.TensorSpec(shape=(1,), dtype=tf.float32)
            )
        )
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=min(128, len(samples)))
        
        dataset = dataset.batch(self.batch_size)
        
        if cache:
            dataset = dataset.cache()
        
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
