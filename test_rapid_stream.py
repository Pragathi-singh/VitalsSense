#!/usr/bin/env python3
"""
Rapid frame stream test - posts 150+ frames to build session buffer and trigger ML inference
"""
import requests
import json
from pathlib import Path
import time

# Configuration
API_URL = "http://localhost:8000/api/predict"
SESSION_ID = "test_rapid_stream"
FRAME_DIR = Path("debug_output/incoming/3682890d-d191-4662-be38-0caedebb7f2b")
TARGET_FRAMES = 160  # Need 150+ for inference

# Get available frames
frames = sorted(FRAME_DIR.glob("*.jpg"))[:TARGET_FRAMES]
print(f"Found {len(frames)} frames to stream")

# Stream frames
buffer_ready_count = 0
ml_bpm_count = 0

for idx, frame_path in enumerate(frames):
    try:
        with open(frame_path, 'rb') as f:
            files = {'file': f}
            params = {
                'session_id': SESSION_ID,
                'frame_index': idx
            }
            
            start = time.time()
            r = requests.post(API_URL, files=files, params=params, timeout=30)
            elapsed = time.time() - start
            
            if r.status_code == 200:
                data = r.json()
                buffer_fill = data.get('buffer_fill', 0.0)
                heart_rate = data.get('heart_rate')
                valid = data.get('valid_prediction', False)
                quality = data.get('signal_quality', 0.0)
                debug = data.get('debug', {})
                buffer_size = debug.get('buffer_size', 0)
                
                # Track milestones
                if buffer_size >= 150 and buffer_ready_count == 0:
                    buffer_ready_count = idx
                    print(f"\n✅ BUFFER READY at frame {idx}!")
                
                if heart_rate is not None and ml_bpm_count == 0:
                    ml_bpm_count = idx
                    print(f"\n🎯 FIRST ML BPM at frame {idx}: {heart_rate} bpm (confidence: {data.get('confidence', 0):.2%})")
                
                # Log progress
                if idx % 20 == 0 or buffer_size >= 150:
                    status = "✅ VALID" if valid else "❌ INVALID"
                    print(
                        f"[{idx:3d}] buffer={buffer_fill:5.1%} ({buffer_size:3d}/150) | "
                        f"bpm={str(heart_rate):>6} | quality={quality:5.1%} | {status} ({elapsed:.2f}s)"
                    )
            else:
                print(f"[{idx}] ERROR status={r.status_code}")
                
    except Exception as e:
        print(f"[{idx}] EXCEPTION: {e}")
        break

print("\n" + "="*80)
print("SUMMARY:")
print(f"  Total frames streamed: {len(frames)}")
print(f"  Buffer ready milestone: frame {buffer_ready_count if buffer_ready_count else 'NOT REACHED'}")
print(f"  First ML prediction: frame {ml_bpm_count if ml_bpm_count else 'NOT REACHED'}")
print("="*80)
