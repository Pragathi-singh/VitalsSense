"""System testing and validation"""
import numpy as np
import cv2
from pathlib import Path
from src.preprocessing.face_detector import FaceDetector
from src.preprocessing.video_processor import VideoProcessor
from src.signal_processing.signal_processor import SignalProcessor
from src.logger import get_logger

logger = get_logger(__name__)


def test_face_detector():
    """Test face detection"""
    logger.info("Testing Face Detector...")
    
    # Create test image
    test_img = np.ones((480, 640, 3), dtype=np.uint8) * 128
    
    detector = FaceDetector()
    landmarks = detector.detect_face(test_img)
    
    logger.info(f"✓ Face Detector initialized (output shape: {landmarks.shape if landmarks is not None else 'N/A'})")
    return True


def test_video_processor():
    """Test video processing"""
    logger.info("Testing Video Processor...")
    
    # Look for first video
    dataset_path = Path('dataset/UBFC')
    videos = list(dataset_path.glob('*/vid.avi'))
    
    if videos:
        video_path = videos[0]
        try:
            processor = VideoProcessor(str(video_path))
            logger.info(f"✓ Video Processor: {processor.frame_count} frames @ {processor.fps} FPS")
            processor.close()
            return True
        except Exception as e:
            logger.error(f"✗ Video Processor failed: {e}")
            return False
    else:
        logger.warning("⚠ No videos found for testing")
        return True


def test_signal_processor():
    """Test signal processing"""
    logger.info("Testing Signal Processor...")
    
    processor = SignalProcessor(fps=30.0)
    
    # Create synthetic signal
    t = np.linspace(0, 10, 300)
    signal = np.sin(2 * np.pi * 1.5 * t)  # 90 BPM
    
    filtered = processor.apply_butterworth_filter(signal)
    bpm, conf = processor.estimate_heart_rate_from_fft(filtered)
    quality = processor.compute_signal_quality(filtered)
    
    logger.info(f"✓ Signal Processor: Estimated BPM={bpm:.1f}, Quality={quality:.3f}")
    return abs(bpm - 90) < 10


def test_configuration():
    """Test configuration loading"""
    logger.info("Testing Configuration...")
    
    from src.config_loader import config
    
    try:
        dataset_path = config.get('dataset.path')
        window_size = config.get('preprocessing.window_size')
        logger.info(f"✓ Configuration loaded: dataset={dataset_path}, window={window_size}")
        return True
    except Exception as e:
        logger.error(f"✗ Configuration failed: {e}")
        return False


def test_logging():
    """Test logging system"""
    logger.info("Testing Logging System...")
    logger.warning("✓ This is a warning message")
    logger.info("✓ Logging system working")
    return True


def run_all_tests():
    """Run all tests"""
    logger.info("="*80)
    logger.info("SYSTEM VALIDATION TESTS")
    logger.info("="*80)
    
    tests = [
        ("Configuration", test_configuration),
        ("Logging", test_logging),
        ("Face Detector", test_face_detector),
        ("Video Processor", test_video_processor),
        ("Signal Processor", test_signal_processor),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            logger.error(f"✗ {name} failed with exception: {e}")
            results.append((name, False))
    
    logger.info("\n" + "="*80)
    logger.info("TEST RESULTS")
    logger.info("="*80)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        logger.info(f"{status}: {name}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    logger.info("="*80)
    
    return all(r[1] for r in results)


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
