"""Complete training pipeline"""
import tensorflow as tf
from tensorflow import keras
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import importlib.util
from src.models.rppg_model import build_rppg_model
from src.training.data_loader import DataLoader, DataGenerator
from src.training.training_utils import CustomMetrics, CosineAnnealingScheduler, MixedPrecisionTrainer, StochasticWeightAveraging, TrainingConfig
from src.config_loader import config
from src.logger import get_logger

logger = get_logger(__name__)


class Trainer:
    """Complete training pipeline"""
    
    def __init__(self, config: TrainingConfig = None):
        self.config = config or TrainingConfig()
        self.model = None
        self.history = None
        self.metrics_history = None
        
        if self.config.use_mixed_precision:
            MixedPrecisionTrainer.setup()
    
    def build_model(self, input_shape=(300, 64, 64, 3)):
        """Build model"""
        self.model = build_rppg_model(
            input_shape=input_shape,
            lstm_units=64,
            transformer_heads=2,
            transformer_layers=1,
            dropout_rate=0.2,
            l2_reg=0.00005
        )
        
        # Compile model
        optimizer = keras.optimizers.AdamW(
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            global_clipnorm=self.config.gradient_clip
        )
        
        if self.config.use_mixed_precision:
            optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
        
        self.model.compile(
            optimizer=optimizer,
            loss=keras.losses.Huber(delta=5.0),
            metrics=['mse', 'mae']
        )
        
        logger.info("Model built and compiled")
        self.model.summary()
    
    def load_and_prepare_data(self, processed_data_path: str):
        """Load and prepare data"""
        # Load data
        data_loader = DataLoader(processed_data_path)
        data_loader.filter_by_quality(min_quality=0.45)
        data_loader.filter_by_ground_truth()
        
        # Split by subject for better generalization
        train_samples, val_samples, test_samples = data_loader.split_by_subject()
        
        # Create datasets
        data_gen_train = DataGenerator(
            batch_size=self.config.batch_size,
            augment=self.config.data_augmentation,
            augment_intensity=self.config.augmentation_intensity
        )
        
        data_gen_val = DataGenerator(batch_size=self.config.batch_size, augment=False)
        data_gen_test = DataGenerator(batch_size=self.config.batch_size, augment=False)
        
        self.train_dataset = data_gen_train.create_dataset(train_samples, shuffle=True)
        self.val_dataset = data_gen_val.create_dataset(val_samples, shuffle=False)
        self.test_dataset = data_gen_test.create_dataset(test_samples, shuffle=False)
        
        logger.info(f"Data loaded and prepared")
        
        return train_samples, val_samples, test_samples
    
    def train(self):
        """Train model"""
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first")
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_mae',
                patience=self.config.early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                'models/best_model.keras',
                monitor='val_mae',
                save_best_only=True,
                verbose=1
            ),
            CosineAnnealingScheduler(
                initial_lr=self.config.learning_rate,
                total_epochs=self.config.epochs,
                warmup_steps=self.config.warmup_steps
            ),
            StochasticWeightAveraging(start_epoch=max(self.config.epochs // 2, self.config.warmup_steps + 1))
        ]
        if importlib.util.find_spec('tensorboard') is not None:
            callbacks.insert(
                2,
                keras.callbacks.TensorBoard(
                    log_dir='logs/tensorboard',
                    histogram_freq=0,
                    write_graph=True
                )
            )
        else:
            logger.warning("TensorBoard is not installed; continuing without TensorBoard callback")
        
        # Train
        self.history = self.model.fit(
            self.train_dataset,
            validation_data=self.val_dataset,
            epochs=self.config.epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Training completed")
        
        # Save model
        self.model.save('models/rppg_model.h5')
        self.model.save('models/rppg_model.keras')
        logger.info("Model saved to models/rppg_model.h5 and models/rppg_model.keras")
    
    def evaluate(self):
        """Evaluate on test set"""
        if self.model is None:
            raise ValueError("Model not built")
        
        test_loss, test_mse, test_mae = self.model.evaluate(self.test_dataset, verbose=1)
        
        logger.info(f"Test Loss: {test_loss:.4f}, Test MAE: {test_mae:.4f}")
        
        return {
            'test_loss': float(test_loss),
            'test_mse': float(test_mse),
            'test_mae': float(test_mae)
        }
    
    def save_history(self, output_path: str = 'outputs/training_history.json'):
        """Save training history"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        history_dict = {
            'loss': [float(x) for x in self.history.history['loss']],
            'val_loss': [float(x) for x in self.history.history['val_loss']],
            'mae': [float(x) for x in self.history.history['mae']],
            'val_mae': [float(x) for x in self.history.history['val_mae']]
        }
        
        with open(output_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        logger.info(f"Training history saved to {output_path}")


def run_training_pipeline(processed_data_path: str):
    """Run complete training pipeline"""
    logger.info("Starting training pipeline...")
    
    # Create trainer
    training_config = TrainingConfig()
    training_config.save('outputs/training_config.json')
    
    trainer = Trainer(training_config)
    
    # Build model
    trainer.build_model()
    
    # Load and prepare data
    train_samples, val_samples, test_samples = trainer.load_and_prepare_data(processed_data_path)
    
    # Train
    trainer.train()
    
    # Evaluate
    test_metrics = trainer.evaluate()
    
    # Save history
    trainer.save_history()
    
    logger.info("Training pipeline completed")
    
    return trainer, test_metrics
