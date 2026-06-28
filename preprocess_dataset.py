"""Main preprocessing script"""
import sys
from pathlib import Path
from src.preprocessing.preprocessing_pipeline import PreprocessingPipeline
from src.logger import get_logger
from src.config_loader import config

logger = get_logger(__name__)


def main():
    """Run preprocessing pipeline"""
    logger.info("=" * 80)
    logger.info("rPPG Preprocessing Pipeline")
    logger.info("=" * 80)
    
    dataset_path = config.get('dataset.path', 'dataset/UBFC')
    processed_path = config.get('dataset.processed_path', 'processed')
    
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Output path: {processed_path}")
    
    # Check dataset exists
    if not Path(dataset_path).exists():
        logger.error(f"Dataset not found: {dataset_path}")
        return
    
    # Create pipeline
    pipeline = PreprocessingPipeline()
    
    # Process dataset
    results = pipeline.process_dataset(dataset_path)
    
    # Save results
    pipeline.save_processed_data(results, processed_path)
    
    logger.info("=" * 80)
    logger.info("Preprocessing completed successfully")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
