#!/usr/bin/env python
"""
Simplified training script with synthetic data for demonstration
"""
import os
import numpy as np
import json
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# TensorFlow import
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    print(f"✓ TensorFlow {tf.__version__} loaded")
except ImportError:
    logger.error("TensorFlow not installed")
    exit(1)


def create_synthetic_dataset(num_samples=500):
    """Create synthetic training data for demonstration"""
    logger.info("=" * 80)
    logger.info("Creating synthetic dataset for training")
    logger.info("=" * 80)
    
    # Create synthetic video frames (300 frames per sample, 64x64, RGB)
    X = np.random.rand(num_samples, 300, 64, 64, 3).astype(np.float32) 
    # BPM labels (60-100 range typical for resting heart rate)
    y = np.random.uniform(60, 100, num_samples).astype(np.float32)
    
    logger.info(f"Synthetic X shape: {X.shape}")
    logger.info(f"Synthetic y shape: {y.shape}")
    logger.info(f"BPM range: {y.min():.1f} - {y.max():.1f}")
    
    return X, y


def build_model():
    """Build the rPPG model"""
    logger.info("Building CNN-LSTM model...")
    
    inputs = keras.Input(shape=(300, 64, 64, 3))
    
    # 3D CNN feature extraction
    x = layers.Conv3D(32, (3, 3, 3), padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D((2, 2, 2))(x)
    
    x = layers.Conv3D(64, (3, 3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D((2, 2, 2))(x)
    
    x = layers.Conv3D(128, (3, 3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling3D()(x)
    
    # Dense layers
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    # Output layer (BPM prediction)
    outputs = layers.Dense(1)(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model


def train_model():
    """Train the model"""
    logger.info("=" * 80)
    logger.info("rPPG AI Model Training - Synthetic Data Demo")
    logger.info("=" * 80)
    
    # Create synthetic data
    X, y = create_synthetic_dataset(num_samples=500)
    
    # Split data
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Testing samples: {len(X_test)}")
    
    # Build model
    model = build_model()
    model.summary()
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    logger.info("Starting training...")
    
    # Train with a small number of epochs for demo
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=10,  # Short for demo
        validation_split=0.1,
        verbose=1
    )
    
    # Evaluate
    logger.info("Evaluating model...")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    logger.info(f"Test MAE: {test_mae:.2f} BPM")
    logger.info(f"Test Loss: {test_loss:.4f}")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/rppg_model.h5'
    model.save(model_path)
    logger.info(f"✓ Model saved to {model_path}")
    
    # Save training history
    os.makedirs('outputs', exist_ok=True)
    history_data = {
        'loss': [float(x) for x in history.history['loss']],
        'mae': [float(x) for x in history.history['mae']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'val_mae': [float(x) for x in history.history['val_mae']],
        'test_mae': float(test_mae),
        'test_loss': float(test_loss),
        'timestamp': datetime.now().isoformat()
    }
    
    with open('outputs/training_history.json', 'w') as f:
        json.dump(history_data, f, indent=2)
    
    logger.info("✓ Training history saved")
    
    logger.info("=" * 80)
    logger.info("Training Complete!")
    logger.info("=" * 80)
    logger.info(f"Model Location: {model_path}")
    logger.info(f"Model Size: {os.path.getsize(model_path) / (1024*1024):.1f} MB")


if __name__ == '__main__':
    train_model()
