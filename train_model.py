"""Main training script"""
import sys
from pathlib import Path
from src.training.trainer import Trainer
from src.training.training_utils import TrainingConfig
from src.logger import get_logger
from src.config_loader import config

logger = get_logger(__name__)


def main():
    """Run training pipeline"""
    logger.info("=" * 80)
    logger.info("rPPG Model Training Pipeline")
    logger.info("=" * 80)
    
    processed_path = config.get('dataset.processed_path', 'processed')
    
    # Check processed data exists
    if not Path(processed_path).exists():
        logger.error(f"Processed data not found: {processed_path}")
        logger.error("Please run preprocess_dataset.py first")
        return
    
    # Create trainer
    training_config = TrainingConfig()
    training_config.batch_size = config.get('training.batch_size', 32)
    training_config.epochs = config.get('training.epochs', 150)
    training_config.learning_rate = config.get('training.learning_rate', 0.001)
    training_config.weight_decay = config.get('training.weight_decay', 0.0001)
    training_config.early_stopping_patience = config.get('training.early_stopping_patience', 15)
    training_config.use_mixed_precision = config.get('training.use_mixed_precision', True)
    training_config.data_augmentation = config.get('training.data_augmentation', True)
    
    trainer = Trainer(training_config)
    
    # Build model
    logger.info("Building model...")
    trainer.build_model()
    
    # Load and prepare data
    logger.info("Loading and preparing data...")
    train_samples, val_samples, test_samples = trainer.load_and_prepare_data(processed_path)
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Evaluate
    logger.info("Evaluating model...")
    test_metrics = trainer.evaluate()
    
    # Save history
    trainer.save_history()
    
    logger.info("=" * 80)
    logger.info("Training completed successfully")
    logger.info(f"Test MAE: {test_metrics['test_mae']:.4f}")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
