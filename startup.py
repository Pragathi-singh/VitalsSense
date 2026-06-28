"""Complete system startup script"""
import subprocess
import sys
import time
from pathlib import Path
from src.logger import get_logger
from src.utils import print_banner

logger = get_logger(__name__)


def run_quickstart():
    """Run quickstart verification"""
    logger.info("Running system verification...")
    result = subprocess.run([sys.executable, 'quickstart.py'], capture_output=False)
    return result.returncode == 0


def run_tests():
    """Run system tests"""
    logger.info("Running system tests...")
    result = subprocess.run([sys.executable, 'test_system.py'], capture_output=False)
    return result.returncode == 0


def main():
    """Main startup"""
    print_banner()
    
    print("\n" + "="*80)
    print("SYSTEM STARTUP")
    print("="*80)
    
    # Run verification
    print("\n1. Running environment verification...")
    if not run_quickstart():
        logger.error("Environment verification failed")
        sys.exit(1)
    
    time.sleep(1)
    
    # Run tests
    print("\n2. Running system tests...")
    if not run_tests():
        logger.error("System tests failed")
        sys.exit(1)
    
    print("\n" + "="*80)
    print("SYSTEM READY FOR TRAINING ✓")
    print("="*80)
    
    print("\nNext steps:")
    print("1. python preprocess_dataset.py")
    print("2. python train_model.py")
    print("3. python run_api.py")
    print("4. python run_monitoring.py")
    print("5. cd frontend && npm run dev")


if __name__ == '__main__':
    main()
