"""Real-time webcam monitoring"""
import sys
from src.inference.inference_engine import WebcamMonitor
from src.logger import get_logger
from src.config_loader import config

logger = get_logger(__name__)


def main():
    """Run real-time webcam monitoring"""
    logger.info("=" * 80)
    logger.info("rPPG Real-Time Webcam Monitor")
    logger.info("=" * 80)
    
    model_path = config.get('inference.model_path', 'models/rppg_model.h5')
    camera_id = 0
    fps = 30
    
    logger.info(f"Model path: {model_path}")
    logger.info(f"Camera ID: {camera_id}")
    logger.info("Starting monitoring...")
    
    # Create and run monitor
    monitor = WebcamMonitor(model_path, camera_id=camera_id, fps=fps)
    monitor.run()
    
    logger.info("=" * 80)
    logger.info("Monitoring completed")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
