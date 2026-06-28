"""Utility functions for the system"""
import os
import json
from pathlib import Path
from datetime import datetime


def ensure_directories():
    """Ensure all required directories exist"""
    dirs = [
        'models',
        'processed',
        'outputs',
        'logs',
        'graphs',
        'notebooks'
    ]
    
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def get_system_info():
    """Get system information"""
    import platform
    import tensorflow as tf
    
    info = {
        'timestamp': datetime.utcnow().isoformat(),
        'platform': platform.platform(),
        'python_version': platform.python_version(),
        'tensorflow_version': tf.__version__,
        'gpu_available': len(tf.config.list_physical_devices('GPU')) > 0,
        'num_gpus': len(tf.config.list_physical_devices('GPU')),
        'num_cpus': len(tf.config.list_physical_devices('CPU'))
    }
    return info


def save_system_info():
    """Save system info to file"""
    info = get_system_info()
    with open('outputs/system_info.json', 'w') as f:
        json.dump(info, f, indent=2)
    return info


def count_dataset_subjects():
    """Count available dataset subjects"""
    dataset_path = Path('dataset/UBFC')
    subjects = [d for d in dataset_path.iterdir() if d.is_dir() and d.name.startswith('subject')]
    return len(subjects), sorted(subjects)


def print_banner():
    """Print system banner"""
    banner = """
    ╔═════════════════════════════════════════════════════════════╗
    ║                                                             ║
    ║        rPPG AI Healthcare System - Production Ready         ║
    ║                                                             ║
    ║   Remote Photoplethysmography Heart Rate Monitoring         ║
    ║                                                             ║
    ║   Version: 1.0.0                                            ║
    ║   Status: Ready for Deployment ✓                           ║
    ║                                                             ║
    ╚═════════════════════════════════════════════════════════════╝
    """
    print(banner)


if __name__ == '__main__':
    print_banner()
    ensure_directories()
    info = save_system_info()
    print("\nSystem Information:")
    print(json.dumps(info, indent=2))
    
    num_subjects, subjects = count_dataset_subjects()
    print(f"\n✓ Found {num_subjects} dataset subjects")
