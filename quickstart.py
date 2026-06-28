#!/usr/bin/env python3
"""Quick start guide and system verification"""
import sys
from pathlib import Path
from src.logger import get_logger
from src.utils import print_banner, ensure_directories, save_system_info, count_dataset_subjects

logger = get_logger(__name__)


def verify_environment():
    """Verify environment and dependencies"""
    print("\n" + "="*80)
    print("ENVIRONMENT VERIFICATION")
    print("="*80)
    
    # Check directories
    print("\n✓ Checking directories...")
    ensure_directories()
    print("  ✓ All directories exist")
    
    # Check dataset
    print("\n✓ Checking dataset...")
    num_subjects, _ = count_dataset_subjects()
    if num_subjects > 0:
        print(f"  ✓ Found {num_subjects} dataset subjects")
    else:
        print("  ✗ No dataset found")
        return False
    
    # Check system info
    print("\n✓ System Information:")
    info = save_system_info()
    print(f"  Platform: {info['platform']}")
    print(f"  Python: {info['python_version']}")
    print(f"  TensorFlow: {info['tensorflow_version']}")
    print(f"  GPU Available: {info['gpu_available']}")
    
    # Check model
    print("\n✓ Checking model...")
    if Path('models/rppg_model.h5').exists():
        print("  ✓ Model found")
    else:
        print("  ⚠ Model not found (will be created during training)")
    
    print("\n" + "="*80)
    print("VERIFICATION COMPLETE ✓")
    print("="*80)
    
    return True


def print_next_steps():
    """Print next steps"""
    steps = """
╔═════════════════════════════════════════════════════════════════════════╗
║                          NEXT STEPS                                     ║
╠═════════════════════════════════════════════════════════════════════════╣
║                                                                         ║
║  Step 1: PREPROCESS DATASET (15-30 min on GPU, 1-2 hours on CPU)       ║
║  ────────────────────────────────────────────────────────────────      ║
║    python preprocess_dataset.py                                         ║
║                                                                         ║
║    This will:                                                           ║
║    • Extract faces from all videos                                      ║
║    • Generate ROI sequences                                             ║
║    • Compute signal features                                            ║
║    • Cache processed data                                               ║
║                                                                         ║
║  ─────────────────────────────────────────────────────────────────     ║
║                                                                         ║
║  Step 2: TRAIN MODEL (1-2 hours on GPU, 4-6 hours on CPU)              ║
║  ───────────────────────────────────────────────────────────           ║
║    python train_model.py                                                ║
║                                                                         ║
║    This will:                                                           ║
║    • Load processed data                                                ║
║    • Build CNN-Transformer-LSTM model                                   ║
║    • Train with subject-based split                                     ║
║    • Generate evaluation metrics & plots                                ║
║                                                                         ║
║  ─────────────────────────────────────────────────────────────────     ║
║                                                                         ║
║  Step 3: START BACKEND API (Terminal 1)                                ║
║  ─────────────────────────────────                                     ║
║    python run_api.py                                                    ║
║                                                                         ║
║    API will be available at:                                            ║
║    • http://localhost:8000                                              ║
║    • http://localhost:8000/docs (Interactive docs)                     ║
║                                                                         ║
║  ─────────────────────────────────────────────────────────────────     ║
║                                                                         ║
║  Step 4: RUN WEBCAM MONITOR (Terminal 2)                               ║
║  ───────────────────────────────────────                               ║
║    python run_monitoring.py                                             ║
║                                                                         ║
║    • Shows real-time BPM prediction                                     ║
║    • Press 'q' to exit                                                  ║
║    • Requires webcam                                                    ║
║                                                                         ║
║  ─────────────────────────────────────────────────────────────────     ║
║                                                                         ║
║  Step 5: START FRONTEND DASHBOARD (Terminal 3)                         ║
║  ──────────────────────────────────────────────                        ║
║    cd frontend                                                          ║
║    npm install                                                          ║
║    npm run dev                                                          ║
║                                                                         ║
║    Dashboard at: http://localhost:3000                                  ║
║                                                                         ║
║  ─────────────────────────────────────────────────────────────────     ║
║                                                                         ║
║  OUTPUTS                                                                ║
║  ───────                                                                ║
║  • processed/: Preprocessed dataset                                     ║
║  • models/rppg_model.h5: Trained model                                  ║
║  • outputs/: Training history & metrics                                 ║
║  • graphs/: Evaluation plots                                            ║
║  • logs/: System logs                                                   ║
║                                                                         ║
║  DOCUMENTATION                                                          ║
║  ──────────────                                                         ║
║  • README.md: Complete documentation                                    ║
║  • configs/config.yaml: Configuration options                           ║
║                                                                         ║
╚═════════════════════════════════════════════════════════════════════════╝
"""
    print(steps)


def main():
    """Run quickstart"""
    print_banner()
    
    if not verify_environment():
        logger.error("Environment verification failed")
        sys.exit(1)
    
    print_next_steps()
    
    logger.info("System is ready! Follow the steps above to begin.")


if __name__ == '__main__':
    main()
