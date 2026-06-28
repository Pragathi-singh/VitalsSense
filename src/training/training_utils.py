"""Custom training utilities and callbacks"""
import tensorflow as tf
from tensorflow import keras
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List
from src.logger import get_logger

logger = get_logger(__name__)


class CustomMetrics(keras.callbacks.Callback):
    """Custom metrics tracking during training"""
    
    def __init__(self, val_dataset, output_path: str):
        super().__init__()
        self.val_dataset = val_dataset
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.metrics_history = {
            'mae': [],
            'rmse': [],
            'r2': [],
            'pearson': []
        }
    
    def on_epoch_end(self, epoch, logs=None):
        """Compute custom metrics on validation set"""
        val_predictions = []
        val_targets = []
        
        for x, y in self.val_dataset:
            preds = self.model.predict(x, verbose=0)
            val_predictions.extend(preds.flatten().tolist())
            val_targets.extend(y.numpy().flatten().tolist())
        
        val_predictions = np.array(val_predictions)
        val_targets = np.array(val_targets)
        
        # MAE
        mae = np.mean(np.abs(val_predictions - val_targets))
        
        # RMSE
        rmse = np.sqrt(np.mean((val_predictions - val_targets) ** 2))
        
        # R2
        ss_res = np.sum((val_targets - val_predictions) ** 2)
        ss_tot = np.sum((val_targets - np.mean(val_targets)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        # Pearson correlation
        pearson = np.corrcoef(val_predictions, val_targets)[0, 1]
        
        self.metrics_history['mae'].append(float(mae))
        self.metrics_history['rmse'].append(float(rmse))
        self.metrics_history['r2'].append(float(r2))
        self.metrics_history['pearson'].append(float(pearson) if not np.isnan(pearson) else 0.0)
        
        logger.info(f"Epoch {epoch}: MAE={mae:.3f}, RMSE={rmse:.3f}, R²={r2:.3f}, Pearson={pearson:.3f}")


class CosineAnnealingScheduler(keras.callbacks.Callback):
    """Cosine annealing learning rate scheduler"""
    
    def __init__(self, initial_lr: float, total_epochs: int, warmup_steps: int = 0):
        super().__init__()
        self.initial_lr = initial_lr
        self.total_epochs = total_epochs
        self.warmup_steps = warmup_steps
    
    def on_epoch_begin(self, epoch, logs=None):
        """Update learning rate"""
        if epoch < self.warmup_steps:
            # Warmup
            lr = self.initial_lr * (epoch + 1) / max(self.warmup_steps, 1)
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_steps) / max(self.total_epochs - self.warmup_steps, 1)
            lr = self.initial_lr * 0.5 * (1 + np.cos(np.pi * progress))
        
        learning_rate = self.model.optimizer.learning_rate
        if hasattr(learning_rate, "assign"):
            learning_rate.assign(lr)
        else:
            self.model.optimizer.learning_rate = lr


class StochasticWeightAveraging(keras.callbacks.Callback):
    """Simple stochastic weight averaging over late training epochs."""

    def __init__(self, start_epoch: int = 10):
        super().__init__()
        self.start_epoch = max(start_epoch, 1)
        self._averaged_weights = None
        self._num_updates = 0

    def on_epoch_end(self, epoch, logs=None):
        if epoch + 1 < self.start_epoch:
            return
        weights = self.model.get_weights()
        if self._averaged_weights is None:
            self._averaged_weights = [np.array(weight, copy=True) for weight in weights]
            self._num_updates = 1
            return
        self._num_updates += 1
        alpha = 1.0 / float(self._num_updates)
        self._averaged_weights = [previous + alpha * (current - previous) for previous, current in zip(self._averaged_weights, weights)]

    def on_train_end(self, logs=None):
        if self._averaged_weights is not None:
            self.model.set_weights(self._averaged_weights)


class MixedPrecisionTrainer:
    """Mixed precision training utility"""
    
    @staticmethod
    def setup():
        """Setup mixed precision"""
        if tf.config.list_physical_devices('GPU'):
            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            logger.info("Mixed precision training enabled")
        else:
            tf.keras.mixed_precision.set_global_policy('float32')
            logger.warning("TensorFlow GPU not available; using float32 because CPU MaxPool3D has no float16 kernel")
    
    @staticmethod
    def create_optimizer(learning_rate: float, weight_decay: float = 0.0):
        """Create optimizer with mixed precision"""
        optimizer = keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            global_clipnorm=1.0
        )
        optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
        return optimizer


class TrainingConfig:
    """Training configuration"""
    
    def __init__(self):
        self.batch_size = 32
        self.epochs = 25
        self.learning_rate = 0.001
        self.warmup_steps = 5
        self.weight_decay = 0.0001
        self.gradient_clip = 1.0
        self.early_stopping_patience = 5
        self.use_mixed_precision = True
        self.data_augmentation = True
        self.augmentation_intensity = 0.1
        self.validation_frequency = 1
        self.output_dir = "outputs"
    
    def to_dict(self) -> Dict:
        return vars(self)
    
    def save(self, path: str):
        """Save config to file"""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
