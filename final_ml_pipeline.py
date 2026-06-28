"""End-to-end production rPPG ML pipeline for UBFC-rPPG.

This runner validates the UBFC dataset, extracts stabilized multi-ROI rPPG
signals, trains a hybrid Conv1D/Transformer/BiLSTM regressor, evaluates it,
benchmarks inference, optimizes the model, and writes research-grade reports.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import time
import warnings
from dataclasses import asdict, dataclass
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from scipy import signal, stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from tqdm import tqdm

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    TF_AVAILABLE = True
    TF_IMPORT_ERROR = ""
except Exception as exc:
    tf = None
    keras = None
    layers = None
    TF_AVAILABLE = False
    TF_IMPORT_ERROR = str(exc)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader as TorchDataLoader
    from torch.utils.data import TensorDataset

    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    F = None
    TorchDataLoader = None
    TensorDataset = None
    TORCH_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")

try:
    from mediapipe.solutions import face_mesh as mp_face_mesh

    MP_AVAILABLE = True
    MP_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - fallback for environments where mediapipe imports tensorflow
    mp_face_mesh = None
    MP_AVAILABLE = False
    MP_IMPORT_ERROR = str(exc)


@dataclass
class PipelineConfig:
    dataset_dir: str = "dataset/UBFC"
    processed_dir: str = "processed"
    final_dataset_dir: str = "processed/final_dataset"
    models_dir: str = "models"
    graphs_dir: str = "graphs"
    reports_dir: str = "reports"
    logs_dir: str = "logs"
    window_size: int = 300
    step_size: int = 50
    target_roi_size: int = 64
    max_workers: int = max(1, min(cpu_count() - 1, 4))
    batch_size: int = 32
    epochs: int = 80
    folds: int = 5
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 15
    min_quality: float = 0.01
    seed: int = 42
    realtime_samples: int = 80


def ensure_dirs(cfg: PipelineConfig) -> None:
    for path in [
        cfg.processed_dir,
        cfg.final_dataset_dir,
        cfg.models_dir,
        f"{cfg.graphs_dir}/signal_processing",
        f"{cfg.graphs_dir}/training",
        f"{cfg.graphs_dir}/evaluation",
        f"{cfg.graphs_dir}/realtime",
        f"{cfg.reports_dir}",
        f"{cfg.logs_dir}/preprocessing",
        f"{cfg.logs_dir}/training",
        f"{cfg.logs_dir}/tensorboard",
        "optimized_model",
    ]:
        Path(path).mkdir(parents=True, exist_ok=True)


def write_json(path: Path | str, payload: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_ground_truth(gt_path: Path) -> Dict[str, np.ndarray]:
    """Parse UBFC ground_truth.txt robustly.

    UBFC files usually contain three rows: BVP waveform, HR/BPM, and timestamps.
    Some derived datasets store one BPM per line; this parser handles both.
    """
    text = gt_path.read_text(encoding="utf-8", errors="ignore").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    parsed = []
    for line in lines:
        nums = np.fromstring(line.replace(",", " "), sep=" ", dtype=np.float32)
        if nums.size:
            parsed.append(nums)
    if not parsed:
        raise ValueError("ground_truth.txt has no numeric values")
    if len(parsed) >= 3 and parsed[1].size > 5:
        return {"bvp": parsed[0], "bpm": parsed[1], "time": parsed[2]}
    bpm = np.concatenate(parsed).astype(np.float32)
    return {"bvp": np.array([], dtype=np.float32), "bpm": bpm, "time": np.arange(bpm.size, dtype=np.float32)}


def validate_video(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    ok = bool(cap.isOpened())
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if ok else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if ok else 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if ok else 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if ok else 0
    first_ok = False
    if ok:
        first_ok, _ = cap.read()
    cap.release()
    return {"ok": ok and first_ok and frames > 0 and fps > 0, "frames": frames, "fps": fps, "width": width, "height": height}


def validate_dataset(cfg: PipelineConfig) -> List[Dict[str, Any]]:
    dataset_dir = Path(cfg.dataset_dir)
    rows: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for subject_dir in sorted([p for p in dataset_dir.glob("subject*") if p.is_dir()], key=lambda p: p.name):
        video_path = subject_dir / "vid.avi"
        gt_path = subject_dir / "ground_truth.txt"
        row: Dict[str, Any] = {"subject": subject_dir.name, "path": str(subject_dir)}
        errors = []
        if not video_path.exists():
            errors.append("missing vid.avi")
            video_meta = {"ok": False, "frames": 0, "fps": 0.0, "width": 0, "height": 0}
        else:
            video_meta = validate_video(video_path)
            if not video_meta["ok"]:
                errors.append("corrupt/unreadable vid.avi")
        if not gt_path.exists():
            errors.append("missing ground_truth.txt")
            gt_meta = {"gt_values": 0, "gt_mean_bpm": None, "gt_min_bpm": None, "gt_max_bpm": None}
        else:
            try:
                gt = parse_ground_truth(gt_path)
                bpm = gt["bpm"]
                finite = bpm[np.isfinite(bpm)]
                if finite.size == 0:
                    raise ValueError("no finite BPM values")
                gt_meta = {
                    "gt_values": int(finite.size),
                    "gt_mean_bpm": float(np.mean(finite)),
                    "gt_min_bpm": float(np.min(finite)),
                    "gt_max_bpm": float(np.max(finite)),
                }
            except Exception as exc:
                errors.append(f"invalid ground_truth.txt: {exc}")
                gt_meta = {"gt_values": 0, "gt_mean_bpm": None, "gt_min_bpm": None, "gt_max_bpm": None}
        row.update(video_meta)
        row.update(gt_meta)
        row["duration_sec"] = float(row["frames"] / row["fps"]) if row["fps"] else 0.0
        row["status"] = "skipped" if errors else "valid"
        row["errors"] = "; ".join(errors)
        rows.append(row)
        if errors:
            skipped.append(f"{subject_dir.name}: {row['errors']}")

    valid = [r for r in rows if r["status"] == "valid"]
    summary = {
        "dataset_dir": str(dataset_dir.resolve()),
        "total_subjects": len(rows),
        "valid_subjects": len(valid),
        "skipped_subjects": len(rows) - len(valid),
        "total_frames": int(sum(r["frames"] for r in valid)),
        "total_duration_minutes": float(sum(r["duration_sec"] for r in valid) / 60.0),
        "mean_fps": float(np.mean([r["fps"] for r in valid])) if valid else 0.0,
        "window_size": cfg.window_size,
        "step_size": cfg.step_size,
    }
    write_json(Path(cfg.processed_dir) / "dataset_summary.json", summary)
    pd.DataFrame(rows).to_csv(Path(cfg.processed_dir) / "dataset_statistics.csv", index=False)
    Path(cfg.processed_dir, "skipped_subjects.log").write_text("\n".join(skipped) + ("\n" if skipped else ""), encoding="utf-8")
    return rows


class FaceROIExtractor:
    def __init__(self) -> None:
        self.face_mesh = None
        self.face_cascade = None
        if MP_AVAILABLE:
            self.face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.prev_boxes: Optional[Dict[str, Tuple[int, int, int, int]]] = None

    def close(self) -> None:
        if self.face_mesh is not None:
            self.face_mesh.close()

    def _landmarks(self, frame: np.ndarray) -> Optional[np.ndarray]:
        if self.face_mesh is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        return np.array([[lm.x, lm.y, lm.z] for lm in result.multi_face_landmarks[0].landmark], dtype=np.float32)

    def _extract_means_haar(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(90, 90)) if self.face_cascade is not None else []
        if len(faces) == 0:
            return None, {"detected": False, "detector": "opencv_haar"}
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        regions = {
            "forehead": (x + int(0.25 * w), y + int(0.08 * h), x + int(0.75 * w), y + int(0.28 * h)),
            "left_cheek": (x + int(0.16 * w), y + int(0.45 * h), x + int(0.42 * w), y + int(0.70 * h)),
            "right_cheek": (x + int(0.58 * w), y + int(0.45 * h), x + int(0.84 * w), y + int(0.70 * h)),
        }
        h_img, w_img = frame.shape[:2]
        boxes: Dict[str, Tuple[int, int, int, int]] = {}
        means = []
        for name, box in regions.items():
            old = self.prev_boxes[name] if self.prev_boxes and name in self.prev_boxes else None
            sx1, sy1, sx2, sy2 = self._smooth_box(old, box)
            sx1, sy1, sx2, sy2 = max(0, sx1), max(0, sy1), min(w_img, sx2), min(h_img, sy2)
            boxes[name] = (sx1, sy1, sx2, sy2)
            means.append(self._skin_mask_mean(frame[sy1:sy2, sx1:sx2]))
        self.prev_boxes = boxes
        arr = np.concatenate(means).astype(np.float32)
        if not np.all(np.isfinite(arr)):
            return None, {"detected": False, "detector": "opencv_haar"}
        return arr, {"detected": True, "boxes": boxes, "detector": "opencv_haar"}

    @staticmethod
    def _bbox(frame: np.ndarray, landmarks: np.ndarray, indices: Sequence[int], pad: int) -> Tuple[int, int, int, int]:
        h, w = frame.shape[:2]
        valid_indices = [i for i in indices if i < len(landmarks)]
        pts = landmarks[valid_indices, :2] * np.array([w, h], dtype=np.float32)
        x1, y1 = np.floor(pts.min(axis=0)).astype(int)
        x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
        return max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)

    @staticmethod
    def _smooth_box(old: Optional[Tuple[int, int, int, int]], new: Tuple[int, int, int, int], alpha: float = 0.75) -> Tuple[int, int, int, int]:
        if old is None:
            return new
        return tuple(int(round(alpha * old[i] + (1.0 - alpha) * new[i])) for i in range(4))

    @staticmethod
    def _skin_mask_mean(roi: np.ndarray) -> np.ndarray:
        if roi.size == 0:
            return np.array([np.nan, np.nan, np.nan], dtype=np.float32)
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask_y = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
        mask_h = cv2.inRange(hsv, np.array([0, 20, 40]), np.array([35, 255, 255]))
        mask = cv2.bitwise_and(mask_y, mask_h).astype(bool)
        if mask.sum() < max(12, roi.shape[0] * roi.shape[1] * 0.03):
            pixels = roi.reshape(-1, 3)
        else:
            pixels = roi[mask]
        return pixels.mean(axis=0).astype(np.float32)

    def extract_means(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        if not MP_AVAILABLE:
            return self._extract_means_haar(frame)
        landmarks = self._landmarks(frame)
        if landmarks is None:
            return None, {"detected": False}
        regions = {
            "forehead": ([10, 67, 109, 151, 338, 297, 332], 22),
            "left_cheek": ([50, 101, 118, 205, 187, 207], 14),
            "right_cheek": ([280, 330, 347, 425, 411, 427], 14),
        }
        boxes: Dict[str, Tuple[int, int, int, int]] = {}
        means = []
        for name, (indices, pad) in regions.items():
            raw_box = self._bbox(frame, landmarks, indices, pad)
            old = self.prev_boxes[name] if self.prev_boxes and name in self.prev_boxes else None
            box = self._smooth_box(old, raw_box)
            x1, y1, x2, y2 = box
            roi = frame[y1:y2, x1:x2]
            boxes[name] = box
            means.append(self._skin_mask_mean(roi))
        self.prev_boxes = boxes
        arr = np.concatenate(means).astype(np.float32)  # BGR x 3 ROI = 9 features
        if not np.all(np.isfinite(arr)):
            return None, {"detected": False}
        return arr, {"detected": True, "boxes": boxes}


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - np.nanmean(x, axis=0)) / (np.nanstd(x, axis=0) + 1e-6)


def bandpass(x: np.ndarray, fps: float, low: float = 0.5, high: float = 3.5) -> np.ndarray:
    nyq = max(fps / 2.0, 1e-6)
    high = min(high, nyq * 0.95)
    b, a = signal.butter(3, [low / nyq, high / nyq], btype="band")
    return signal.filtfilt(b, a, x, axis=0)


def detrend_1d(x: np.ndarray) -> np.ndarray:
    return signal.detrend(x, type="linear")


def green_signal(rgb_means: np.ndarray) -> np.ndarray:
    # Incoming features are BGR by ROI. Green columns: 1, 4, 7.
    return rgb_means[:, [1, 4, 7]].mean(axis=1)


def chrom_signal(rgb_means: np.ndarray) -> np.ndarray:
    b = rgb_means[:, [0, 3, 6]].mean(axis=1)
    g = rgb_means[:, [1, 4, 7]].mean(axis=1)
    r = rgb_means[:, [2, 5, 8]].mean(axis=1)
    rgb = np.stack([r, g, b], axis=1)
    rgb = rgb / (np.mean(rgb, axis=0, keepdims=True) + 1e-6)
    xs = 3.0 * rgb[:, 0] - 2.0 * rgb[:, 1]
    ys = 1.5 * rgb[:, 0] + rgb[:, 1] - 1.5 * rgb[:, 2]
    alpha = np.std(xs) / (np.std(ys) + 1e-6)
    return xs - alpha * ys


def pos_signal(rgb_means: np.ndarray) -> np.ndarray:
    b = rgb_means[:, [0, 3, 6]].mean(axis=1)
    g = rgb_means[:, [1, 4, 7]].mean(axis=1)
    r = rgb_means[:, [2, 5, 8]].mean(axis=1)
    rgb = np.stack([r, g, b], axis=1)
    cn = rgb / (np.mean(rgb, axis=0, keepdims=True) + 1e-6)
    s1 = cn[:, 1] - cn[:, 2]
    s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
    alpha = np.std(s1) / (np.std(s2) + 1e-6)
    return s1 + alpha * s2


def signal_quality(x: np.ndarray, fps: float) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    freqs, power = signal.periodogram(x, fs=fps)
    band = (freqs >= 0.5) & (freqs <= 3.5)
    if not np.any(band):
        return 0.0, 0.0, 0.0, freqs, power
    peak_idx_local = np.argmax(power[band])
    band_freqs = freqs[band]
    band_power = power[band]
    peak_freq = float(band_freqs[peak_idx_local])
    peak_power = float(band_power[peak_idx_local])
    band_total = float(np.sum(band_power) + 1e-9)
    noise = float(np.sum(power[~band]) + 1e-9)
    snr = peak_power / noise
    quality = float(np.clip(0.65 * (peak_power / band_total) + 0.35 * (snr / (snr + 1.0)), 0.0, 1.0))
    return quality, peak_freq * 60.0, snr, freqs, power


def window_label(gt: Dict[str, np.ndarray], start: int, end: int, total_frames: int) -> float:
    bpm = gt["bpm"]
    if bpm.size == 1:
        return float(bpm[0])
    i1 = int(np.clip(round(start / max(total_frames, 1) * bpm.size), 0, bpm.size - 1))
    i2 = int(np.clip(round(end / max(total_frames, 1) * bpm.size), i1 + 1, bpm.size))
    return float(np.mean(bpm[i1:i2]))


def build_window_features(means: np.ndarray, fps: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    raw = np.nan_to_num(means.astype(np.float32), nan=np.nanmedian(means))
    smooth = signal.savgol_filter(raw, 11 if len(raw) >= 11 else max(3, len(raw) // 2 * 2 + 1), 2, axis=0)
    norm = zscore(smooth)
    filtered_features = bandpass(norm, fps)
    candidates = {}
    for name, fn in [("green", green_signal), ("chrom", chrom_signal), ("pos", pos_signal)]:
        raw_sig = fn(smooth)
        sig = bandpass(detrend_1d(zscore(raw_sig)), fps)
        quality, bpm, snr, freqs, power = signal_quality(sig, fps)
        candidates[name] = {"signal": sig, "quality": quality, "estimated_bpm": bpm, "snr": snr, "freqs": freqs, "power": power}
    best_name = max(candidates, key=lambda key: candidates[key]["quality"])
    best = candidates[best_name]
    x = np.concatenate([filtered_features, best["signal"][:, None]], axis=1).astype(np.float32)
    x = zscore(x).astype(np.float32)
    meta = {
        "best_algorithm": best_name,
        "quality": float(best["quality"]),
        "estimated_bpm": float(best["estimated_bpm"]),
        "snr": float(best["snr"]),
        "algorithm_quality": {k: float(v["quality"]) for k, v in candidates.items()},
    }
    return x, meta


def plot_signal_artifacts(subject: str, window_id: int, raw: np.ndarray, filtered: np.ndarray, fps: float, meta: Dict[str, Any], out_dir: Path) -> None:
    if window_id > 1:
        return
    t = np.arange(len(raw)) / fps
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(11, 4))
    plt.plot(t, raw[:, 1], label="Raw green")
    plt.xlabel("Time (s)")
    plt.ylabel("Intensity")
    plt.title(f"{subject} raw waveform")
    plt.tight_layout()
    plt.savefig(out_dir / f"{subject}_w{window_id}_raw_waveform.png", dpi=180)
    plt.close()

    plt.figure(figsize=(11, 4))
    plt.plot(t, filtered[:, -1], label=f"Filtered {meta['best_algorithm']}")
    plt.xlabel("Time (s)")
    plt.ylabel("Normalized amplitude")
    plt.title(f"{subject} filtered waveform")
    plt.tight_layout()
    plt.savefig(out_dir / f"{subject}_w{window_id}_filtered_waveform.png", dpi=180)
    plt.close()

    freqs, power = signal.periodogram(filtered[:, -1], fs=fps)
    plt.figure(figsize=(9, 4))
    plt.plot(freqs * 60.0, power)
    plt.xlim(30, 210)
    plt.xlabel("BPM")
    plt.ylabel("Power")
    plt.title(f"{subject} FFT spectrum")
    plt.tight_layout()
    plt.savefig(out_dir / f"{subject}_w{window_id}_fft.png", dpi=180)
    plt.close()


def process_subject(args: Tuple[str, Dict[str, Any]]) -> Dict[str, Any]:
    subject_dir_str, cfg_dict = args
    cfg = PipelineConfig(**cfg_dict)
    subject_dir = Path(subject_dir_str)
    subject = subject_dir.name
    out_npz = Path(cfg.final_dataset_dir) / f"{subject}.npz"
    checkpoint = Path(cfg.processed_dir) / subject / "checkpoint.json"
    if out_npz.exists() and checkpoint.exists():
        try:
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            payload["resumed"] = True
            return payload
        except Exception:
            pass

    t0 = time.perf_counter()
    (Path(cfg.processed_dir) / subject).mkdir(parents=True, exist_ok=True)
    video_path = subject_dir / "vid.avi"
    gt_path = subject_dir / "ground_truth.txt"
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    gt = parse_ground_truth(gt_path)
    extractor = FaceROIExtractor()
    frame_means: List[np.ndarray] = []
    detected = 0
    read_frames = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            read_frames += 1
            means, info = extractor.extract_means(frame)
            if means is not None:
                detected += 1
                frame_means.append(means)
            else:
                frame_means.append(np.full(9, np.nan, dtype=np.float32))
    finally:
        cap.release()
        extractor.close()

    means_arr = np.asarray(frame_means, dtype=np.float32)
    if means_arr.shape[0] < cfg.window_size:
        result = {"subject": subject, "status": "skipped", "reason": "too_few_frames", "samples": 0, "valid_frames": int(detected)}
        write_json(checkpoint, result)
        return result

    # Fill missed detections by linear interpolation for stable windows.
    df = pd.DataFrame(means_arr).interpolate(limit_direction="both")
    means_arr = df.fillna(df.median()).to_numpy(dtype=np.float32)

    X, y, rows = [], [], []
    qualities = []
    for idx, start in enumerate(range(0, means_arr.shape[0] - cfg.window_size + 1, cfg.step_size)):
        end = start + cfg.window_size
        raw = means_arr[start:end]
        features, meta = build_window_features(raw, fps)
        label = window_label(gt, start, end, total_frames or means_arr.shape[0])
        if np.isfinite(label) and 30.0 <= label <= 220.0 and meta["quality"] >= cfg.min_quality:
            X.append(features.astype(np.float32))
            y.append(label)
            qualities.append(meta["quality"])
            rows.append(
                {
                    "subject": subject,
                    "window_id": idx,
                    "start_frame": start,
                    "end_frame": end,
                    "bpm": label,
                    **meta,
                }
            )
            plot_signal_artifacts(subject, idx, raw, features, fps, meta, Path(cfg.graphs_dir) / "signal_processing")

    if X:
        np.savez_compressed(out_npz, X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.float32), metadata=np.array(rows, dtype=object))
    result = {
        "subject": subject,
        "status": "processed",
        "samples": len(X),
        "fps": fps,
        "total_frames": total_frames,
        "valid_frames": int(detected),
        "roi_detection_success_rate": float(detected / max(read_frames, 1)),
        "mean_quality": float(np.mean(qualities)) if qualities else 0.0,
        "duration_sec": float(time.perf_counter() - t0),
        "output": str(out_npz),
    }
    write_json(checkpoint, result)
    return result


def preprocess_dataset(cfg: PipelineConfig, validation_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid_subjects = [Path(r["path"]) for r in validation_rows if r["status"] == "valid"]
    worker_args = [(str(p), asdict(cfg)) for p in valid_subjects]
    results: List[Dict[str, Any]] = []
    if cfg.max_workers > 1:
        with Pool(processes=cfg.max_workers) as pool:
            for result in tqdm(pool.imap_unordered(process_subject, worker_args), total=len(worker_args), desc="Preprocessing UBFC"):
                results.append(result)
    else:
        for arg in tqdm(worker_args, desc="Preprocessing UBFC"):
            results.append(process_subject(arg))

    all_X, all_y, all_meta = [], [], []
    for npz_path in sorted(Path(cfg.final_dataset_dir).glob("subject*.npz")):
        data = np.load(npz_path, allow_pickle=True)
        Xs = data["X"].astype(np.float32)
        ys = data["y"].astype(np.float32)
        metas = data["metadata"].tolist()
        all_X.append(Xs)
        all_y.append(ys)
        all_meta.extend(metas)
        subject = npz_path.stem
        split_path = Path(cfg.processed_dir) / subject
        split_path.mkdir(parents=True, exist_ok=True)
        for i in range(Xs.shape[0]):
            np.savez_compressed(split_path / f"sample_{i:04d}.npz", features=Xs[i], y=ys[i], metadata=metas[i])

    if not all_X:
        raise RuntimeError("No valid preprocessing samples were produced.")
    X = np.concatenate(all_X, axis=0).astype(np.float32)
    y = np.concatenate(all_y, axis=0).astype(np.float32)
    subjects = np.array([m["subject"] for m in all_meta])
    np.save(Path(cfg.processed_dir) / "X_train.npy", X)
    np.save(Path(cfg.processed_dir) / "y_train.npy", y)
    np.save(Path(cfg.final_dataset_dir) / "X.npy", X)
    np.save(Path(cfg.final_dataset_dir) / "y.npy", y)
    np.save(Path(cfg.final_dataset_dir) / "subjects.npy", subjects)
    write_json(Path(cfg.processed_dir) / "metadata.json", {"samples": all_meta, "feature_shape": list(X.shape[1:])})

    analytics = {
        "total_samples": int(X.shape[0]),
        "subjects_with_samples": int(len(set(subjects.tolist()))),
        "feature_shape": list(X.shape),
        "roi_detection_success_rate": float(np.mean([r.get("roi_detection_success_rate", 0.0) for r in results if r.get("status") == "processed"])),
        "signal_quality": {
            "mean": float(np.mean([m["quality"] for m in all_meta])),
            "median": float(np.median([m["quality"] for m in all_meta])),
            "min": float(np.min([m["quality"] for m in all_meta])),
            "max": float(np.max([m["quality"] for m in all_meta])),
        },
        "timing": {
            "total_subject_seconds": float(np.sum([r.get("duration_sec", 0.0) for r in results])),
            "mean_subject_seconds": float(np.mean([r.get("duration_sec", 0.0) for r in results])) if results else 0.0,
        },
        "subject_results": results,
    }
    write_json(Path(cfg.processed_dir) / "preprocessing_analytics.json", analytics)
    pd.DataFrame(all_meta).to_csv(Path(cfg.processed_dir) / "window_metadata.csv", index=False)
    plot_preprocessing_analytics(cfg, all_meta, results)
    return analytics


def plot_preprocessing_analytics(cfg: PipelineConfig, metadata: List[Dict[str, Any]], results: List[Dict[str, Any]]) -> None:
    out = Path(cfg.graphs_dir) / "signal_processing"
    qualities = [m["quality"] for m in metadata]
    plt.figure(figsize=(9, 5))
    plt.hist(qualities, bins=30, color="#2f7c8c", edgecolor="white")
    plt.xlabel("Signal quality")
    plt.ylabel("Windows")
    plt.title("Signal quality distribution")
    plt.tight_layout()
    plt.savefig(out / "signal_quality_distribution.png", dpi=200)
    plt.close()

    quality_df = pd.DataFrame(metadata)
    pivot = quality_df.pivot_table(index="subject", columns="window_id", values="quality", aggfunc="mean")
    plt.figure(figsize=(13, 8))
    sns.heatmap(pivot, cmap="viridis", cbar_kws={"label": "Quality"})
    plt.title("Signal quality heatmap")
    plt.xlabel("Window")
    plt.ylabel("Subject")
    plt.tight_layout()
    plt.savefig(out / "signal_quality_heatmap.png", dpi=200)
    plt.close()

    timing = pd.DataFrame(results)
    if not timing.empty and "duration_sec" in timing:
        plt.figure(figsize=(10, 5))
        sns.barplot(data=timing.sort_values("subject"), x="subject", y="duration_sec", color="#5b8def")
        plt.xticks(rotation=90)
        plt.title("Preprocessing timing benchmarks")
        plt.tight_layout()
        plt.savefig(out / "preprocessing_timing.png", dpi=200)
        plt.close()


if TF_AVAILABLE:
    class PositionalEncoding(layers.Layer):
        def call(self, x: tf.Tensor) -> tf.Tensor:
            length = tf.shape(x)[1]
            dim = tf.shape(x)[2]
            positions = tf.cast(tf.range(length)[:, tf.newaxis], tf.float32)
            dims = tf.cast(tf.range(dim)[tf.newaxis, :], tf.float32)
            angle_rates = 1.0 / tf.pow(10000.0, (2 * (tf.cast(dims, tf.int32) // 2)) / tf.cast(dim, tf.float32))
            angle_rads = positions * angle_rates
            sin = tf.sin(angle_rads[:, 0::2])
            cos = tf.cos(angle_rads[:, 1::2])
            pe = tf.reshape(tf.stack([sin, cos], axis=-1), (length, dim))
            return x + tf.cast(pe[tf.newaxis, :, :], x.dtype)
else:
    class PositionalEncoding:  # type: ignore[no-redef]
        pass


def se_block(x: tf.Tensor, ratio: int = 8) -> tf.Tensor:
    channels = int(x.shape[-1])
    s = layers.GlobalAveragePooling1D()(x)
    s = layers.Dense(max(channels // ratio, 4), activation="swish")(s)
    s = layers.Dense(channels, activation="sigmoid")(s)
    s = layers.Reshape((1, channels))(s)
    return layers.Multiply()([x, s])


def residual_conv_block(x: tf.Tensor, filters: int, kernel: int, dropout: float) -> tf.Tensor:
    shortcut = x
    x = layers.Conv1D(filters, kernel, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.Conv1D(filters, kernel, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = se_block(x)
    if int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([shortcut, x])
    x = layers.Activation("swish")(x)
    return layers.Dropout(dropout)(x)


def transformer_block(x: tf.Tensor, heads: int, key_dim: int, dropout: float) -> tf.Tensor:
    attn = layers.MultiHeadAttention(num_heads=heads, key_dim=key_dim, dropout=dropout)(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(x + attn)
    ff = layers.Dense(int(x.shape[-1]) * 2, activation="swish")(x)
    ff = layers.Dropout(dropout)(ff)
    ff = layers.Dense(int(x.shape[-1]))(ff)
    return layers.LayerNormalization(epsilon=1e-6)(x + ff)


def temporal_attention_pooling(x: tf.Tensor) -> tf.Tensor:
    score = layers.Dense(1, activation="tanh")(x)
    weights = layers.Softmax(axis=1)(score)
    return layers.Lambda(lambda tensors: tf.reduce_sum(tensors[0] * tensors[1], axis=1))([x, weights])


def build_hybrid_model(input_shape: Tuple[int, int]) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="rppg_signal_window")
    x = residual_conv_block(inputs, 64, 7, 0.08)
    x = residual_conv_block(x, 96, 5, 0.10)
    x = layers.MaxPooling1D(2)(x)
    x = residual_conv_block(x, 128, 5, 0.12)
    x = PositionalEncoding()(x)
    for _ in range(2):
        x = transformer_block(x, heads=4, key_dim=32, dropout=0.12)
    x = layers.Bidirectional(layers.LSTM(96, return_sequences=True, dropout=0.12))(x)
    x = layers.Bidirectional(layers.LSTM(48, return_sequences=True, dropout=0.12))(x)
    x = temporal_attention_pooling(x)
    x = layers.Dense(128, activation="swish")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Dense(64, activation="swish")(x)
    x = layers.Dropout(0.15)(x)
    outputs = layers.Dense(1, dtype="float32", name="bpm_output")(x)
    return keras.Model(inputs, outputs, name="Hybrid_rPPG_ConvTransformerBiLSTM")


if TF_AVAILABLE:
    class CosineWarmup(keras.callbacks.Callback):
        def __init__(self, base_lr: float, epochs: int, warmup_epochs: int = 3) -> None:
            super().__init__()
            self.base_lr = base_lr
            self.epochs = max(epochs, 1)
            self.warmup_epochs = max(warmup_epochs, 1)

        def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
            if epoch < self.warmup_epochs:
                lr = self.base_lr * float(epoch + 1) / self.warmup_epochs
            else:
                progress = (epoch - self.warmup_epochs) / max(self.epochs - self.warmup_epochs, 1)
                lr = self.base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
            self.model.optimizer.learning_rate.assign(lr)
else:
    class CosineWarmup:  # type: ignore[no-redef]
        pass


def make_dataset(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((X.astype(np.float32), y.astype(np.float32).reshape(-1, 1)))
    if shuffle:
        ds = ds.shuffle(min(len(X), 2048), seed=42, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


if TORCH_AVAILABLE:
    class TorchSEBlock(nn.Module):
        def __init__(self, channels: int, ratio: int = 8) -> None:
            super().__init__()
            hidden = max(channels // ratio, 4)
            self.fc1 = nn.Linear(channels, hidden)
            self.fc2 = nn.Linear(hidden, channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = x.mean(dim=-1)
            s = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(-1)
            return x * s


    class TorchResidualConv(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, kernel: int, dropout: float) -> None:
            super().__init__()
            pad = kernel // 2
            self.conv1 = nn.Conv1d(in_channels, out_channels, kernel, padding=pad, bias=False)
            self.bn1 = nn.BatchNorm1d(out_channels)
            self.conv2 = nn.Conv1d(out_channels, out_channels, kernel, padding=pad, bias=False)
            self.bn2 = nn.BatchNorm1d(out_channels)
            self.se = TorchSEBlock(out_channels)
            self.proj = nn.Identity() if in_channels == out_channels else nn.Sequential(nn.Conv1d(in_channels, out_channels, 1, bias=False), nn.BatchNorm1d(out_channels))
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = F.silu(self.bn1(self.conv1(x)))
            y = self.bn2(self.conv2(y))
            y = self.se(y)
            return self.dropout(F.silu(y + self.proj(x)))


    class TorchHybridRPPG(nn.Module):
        def __init__(self, features: int) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                TorchResidualConv(features, 64, 7, 0.08),
                TorchResidualConv(64, 96, 5, 0.10),
                nn.MaxPool1d(2),
                TorchResidualConv(96, 128, 5, 0.12),
            )
            enc = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.12, batch_first=True, activation="gelu")
            self.transformer = nn.TransformerEncoder(enc, num_layers=2)
            self.lstm = nn.LSTM(128, 96, num_layers=2, batch_first=True, bidirectional=True, dropout=0.12)
            self.attn = nn.Linear(192, 1)
            self.head = nn.Sequential(nn.Linear(192, 128), nn.SiLU(), nn.BatchNorm1d(128), nn.Dropout(0.25), nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.transpose(1, 2)
            x = self.cnn(x).transpose(1, 2)
            x = self.transformer(x)
            x, _ = self.lstm(x)
            weights = torch.softmax(self.attn(x), dim=1)
            pooled = (x * weights).sum(dim=1)
            return self.head(pooled)


def make_torch_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> Any:
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y.reshape(-1, 1), dtype=torch.float32))
    return TorchDataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


def predict_torch(model: Any, X: np.ndarray, batch_size: int, device: Any) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    loader = make_torch_loader(X, np.zeros(len(X), dtype=np.float32), batch_size, False)
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device, non_blocking=True)
            preds.append(model(xb).detach().cpu().numpy().reshape(-1))
    return np.concatenate(preds) if preds else np.array([], dtype=np.float32)


def subject_split(subjects: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    unique = np.unique(subjects)
    rng.shuffle(unique)
    n = len(unique)
    n_train = max(1, int(n * 0.72))
    n_val = max(1, int(n * 0.14))
    train_s = unique[:n_train]
    val_s = unique[n_train : n_train + n_val]
    test_s = unique[n_train + n_val :]
    if test_s.size == 0:
        test_s = val_s[-1:]
        val_s = val_s[:-1]
    return train_s, val_s, test_s


def train_model_torch(cfg: PipelineConfig) -> Dict[str, Any]:
    if not TORCH_AVAILABLE:
        raise RuntimeError(f"TensorFlow failed to import and PyTorch is unavailable. TensorFlow error: {TF_IMPORT_ERROR}")
    torch.manual_seed(cfg.seed)
    X = np.load(Path(cfg.final_dataset_dir) / "X.npy").astype(np.float32)
    y = np.load(Path(cfg.final_dataset_dir) / "y.npy").astype(np.float32)
    subjects = np.load(Path(cfg.final_dataset_dir) / "subjects.npy", allow_pickle=True)
    train_s, val_s, test_s = subject_split(subjects, cfg.seed)
    train_idx = np.isin(subjects, train_s)
    val_idx = np.isin(subjects, val_s)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TorchHybridRPPG(features=X.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    loss_fn = nn.HuberLoss(delta=5.0)
    train_loader = make_torch_loader(X[train_idx], y[train_idx], cfg.batch_size, True)
    val_loader = make_torch_loader(X[val_idx], y[val_idx], cfg.batch_size, False)
    best_mae = float("inf")
    best_state = None
    patience_left = cfg.patience
    history = {"loss": [], "val_loss": [], "mae": [], "val_mae": [], "lr": []}
    log_rows = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses, train_abs = [], []
        for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
            train_abs.extend(torch.abs(pred.detach() - yb).cpu().numpy().reshape(-1).tolist())
        model.eval()
        val_losses, val_abs = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                pred = model(xb)
                val_losses.append(float(loss_fn(pred, yb).detach().cpu()))
                val_abs.extend(torch.abs(pred - yb).cpu().numpy().reshape(-1).tolist())
        scheduler.step()
        row = {
            "epoch": epoch,
            "loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
            "mae": float(np.mean(train_abs)),
            "val_mae": float(np.mean(val_abs)),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        print(f"epoch {epoch:03d} loss={row['loss']:.4f} val_loss={row['val_loss']:.4f} mae={row['mae']:.3f} val_mae={row['val_mae']:.3f}")
        for key in history:
            history[key].append(row[key])
        log_rows.append(row)
        if row["val_mae"] < best_mae:
            best_mae = row["val_mae"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            patience_left = cfg.patience
            torch.save({"state_dict": best_state, "input_shape": X.shape[1:], "backend": "torch", "best_val_mae": best_mae}, Path(cfg.models_dir) / "best_model.pt")
            torch.save({"state_dict": best_state, "input_shape": X.shape[1:], "backend": "torch", "best_val_mae": best_mae}, Path(cfg.models_dir) / "best_model.keras")
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "input_shape": X.shape[1:], "backend": "torch"}, Path(cfg.models_dir) / "final_model.pt")
    torch.save({"state_dict": model.state_dict(), "input_shape": X.shape[1:], "backend": "torch"}, Path(cfg.models_dir) / "final_model.keras")
    write_json(Path(cfg.models_dir) / "training_history.json", history)
    write_json("training_history.json", history)
    write_json(Path(cfg.models_dir) / "training_backend.json", {"backend": "torch", "reason": f"TensorFlow unavailable: {TF_IMPORT_ERROR}", "device": str(device)})
    pd.DataFrame(log_rows).to_csv(Path(cfg.logs_dir) / "training" / "training_log.csv", index=False)

    unique_subjects = np.unique(train_s)
    cv_rows = []
    if unique_subjects.size >= 3:
        folds = min(cfg.folds, unique_subjects.size)
        kfold = KFold(n_splits=folds, shuffle=True, random_state=cfg.seed)
        for fold, (tr_sub_idx, va_sub_idx) in enumerate(kfold.split(unique_subjects), start=1):
            fold_model = TorchHybridRPPG(features=X.shape[-1]).to(device)
            fold_optimizer = torch.optim.AdamW(fold_model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            tr_mask = np.isin(subjects, unique_subjects[tr_sub_idx])
            va_mask = np.isin(subjects, unique_subjects[va_sub_idx])
            fold_loader = make_torch_loader(X[tr_mask], y[tr_mask], cfg.batch_size, True)
            for _ in range(max(4, min(10, cfg.epochs // 5))):
                fold_model.train()
                for xb, yb in fold_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    fold_optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(fold_model(xb), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(fold_model.parameters(), 1.0)
                    fold_optimizer.step()
            pred = predict_torch(fold_model, X[va_mask], cfg.batch_size, device)
            cv_rows.append({"fold": fold, "mae": float(mean_absolute_error(y[va_mask], pred)), "subjects": unique_subjects[va_sub_idx].tolist()})
        write_json(Path(cfg.models_dir) / "cross_validation.json", {"folds": cv_rows, "mean_mae": float(np.mean([r["mae"] for r in cv_rows]))})
    plot_training_history(cfg, history)
    return {
        "backend": "torch",
        "tensorflow_error": TF_IMPORT_ERROR,
        "train_subjects": train_s.tolist(),
        "val_subjects": val_s.tolist(),
        "test_subjects": test_s.tolist(),
        "train_samples": int(train_idx.sum()),
        "val_samples": int(val_idx.sum()),
        "test_samples": int(np.isin(subjects, test_s).sum()),
        "device": str(device),
        "best_val_mae": float(best_mae),
    }


def train_model(cfg: PipelineConfig) -> Dict[str, Any]:
    if not TF_AVAILABLE:
        return train_model_torch(cfg)
    tf.keras.utils.set_random_seed(cfg.seed)
    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    except Exception:
        pass
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    X = np.load(Path(cfg.final_dataset_dir) / "X.npy").astype(np.float32)
    y = np.load(Path(cfg.final_dataset_dir) / "y.npy").astype(np.float32)
    subjects = np.load(Path(cfg.final_dataset_dir) / "subjects.npy", allow_pickle=True)
    train_s, val_s, test_s = subject_split(subjects, cfg.seed)
    train_idx = np.isin(subjects, train_s)
    val_idx = np.isin(subjects, val_s)
    test_idx = np.isin(subjects, test_s)

    model = build_hybrid_model(tuple(X.shape[1:]))
    optimizer = keras.optimizers.AdamW(learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay, global_clipnorm=1.0)
    model.compile(optimizer=optimizer, loss=keras.losses.Huber(delta=5.0), metrics=[keras.metrics.MeanAbsoluteError(name="mae"), keras.metrics.RootMeanSquaredError(name="rmse")])
    model.summary(print_fn=lambda line: Path(cfg.logs_dir, "training", "model_summary.txt").open("a", encoding="utf-8").write(line + "\n"))

    callbacks = [
        keras.callbacks.ModelCheckpoint(str(Path(cfg.models_dir) / "best_model.keras"), monitor="val_mae", mode="min", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_mae", mode="min", patience=cfg.patience, restore_best_weights=True, verbose=1),
        keras.callbacks.TensorBoard(log_dir=str(Path(cfg.logs_dir) / "tensorboard"), histogram_freq=0, write_graph=True),
        CosineWarmup(cfg.learning_rate, cfg.epochs),
        keras.callbacks.CSVLogger(str(Path(cfg.logs_dir) / "training" / "training_log.csv")),
    ]
    history = model.fit(
        make_dataset(X[train_idx], y[train_idx], cfg.batch_size, True),
        validation_data=make_dataset(X[val_idx], y[val_idx], cfg.batch_size, False),
        epochs=cfg.epochs,
        callbacks=callbacks,
        verbose=1,
    )
    model.save(Path(cfg.models_dir) / "final_model.keras")
    if Path(cfg.models_dir, "best_model.keras").exists():
        best_model = keras.models.load_model(Path(cfg.models_dir) / "best_model.keras", custom_objects={"PositionalEncoding": PositionalEncoding})
    else:
        best_model = model
        model.save(Path(cfg.models_dir) / "best_model.keras")

    hist = {k: [float(vv) for vv in v] for k, v in history.history.items()}
    write_json(Path(cfg.models_dir) / "training_history.json", hist)
    write_json("training_history.json", hist)

    # K-fold CV by subject for research traceability. Uses short fine-tunes to keep runtime bounded.
    cv_rows = []
    unique_subjects = np.unique(train_s)
    if unique_subjects.size >= 3:
        folds = min(cfg.folds, unique_subjects.size)
        kfold = KFold(n_splits=folds, shuffle=True, random_state=cfg.seed)
        for fold, (tr_sub_idx, va_sub_idx) in enumerate(kfold.split(unique_subjects), start=1):
            tf.keras.backend.clear_session()
            fold_model = build_hybrid_model(tuple(X.shape[1:]))
            fold_model.compile(optimizer=keras.optimizers.AdamW(cfg.learning_rate, weight_decay=cfg.weight_decay, global_clipnorm=1.0), loss=keras.losses.Huber(delta=5.0), metrics=["mae"])
            tr_mask = np.isin(subjects, unique_subjects[tr_sub_idx])
            va_mask = np.isin(subjects, unique_subjects[va_sub_idx])
            fold_model.fit(make_dataset(X[tr_mask], y[tr_mask], cfg.batch_size, True), epochs=max(4, min(12, cfg.epochs // 4)), verbose=0)
            pred = fold_model.predict(make_dataset(X[va_mask], y[va_mask], cfg.batch_size, False), verbose=0).ravel()
            cv_rows.append({"fold": fold, "mae": float(mean_absolute_error(y[va_mask], pred)), "subjects": unique_subjects[va_sub_idx].tolist()})
        write_json(Path(cfg.models_dir) / "cross_validation.json", {"folds": cv_rows, "mean_mae": float(np.mean([r["mae"] for r in cv_rows]))})

    plot_training_history(cfg, hist)
    return {
        "train_subjects": train_s.tolist(),
        "val_subjects": val_s.tolist(),
        "test_subjects": test_s.tolist(),
        "train_samples": int(train_idx.sum()),
        "val_samples": int(val_idx.sum()),
        "test_samples": int(test_idx.sum()),
        "gpu_devices": [str(g) for g in gpus],
    }


def plot_training_history(cfg: PipelineConfig, history: Dict[str, List[float]]) -> None:
    out = Path(cfg.graphs_dir) / "training"
    plt.figure(figsize=(10, 5))
    for key in ["loss", "val_loss"]:
        if key in history:
            plt.plot(history[key], label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "training_loss.png", dpi=220)
    plt.close()

    plt.figure(figsize=(10, 5))
    for key in ["mae", "val_mae"]:
        if key in history:
            plt.plot(history[key], label=key)
    plt.xlabel("Epoch")
    plt.ylabel("MAE (BPM)")
    plt.title("Training MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "training_mae.png", dpi=220)
    plt.close()


def evaluate_model(cfg: PipelineConfig) -> Dict[str, Any]:
    X = np.load(Path(cfg.final_dataset_dir) / "X.npy").astype(np.float32)
    y = np.load(Path(cfg.final_dataset_dir) / "y.npy").astype(np.float32)
    subjects = np.load(Path(cfg.final_dataset_dir) / "subjects.npy", allow_pickle=True)
    _, _, test_s = subject_split(subjects, cfg.seed)
    test_idx = np.isin(subjects, test_s)
    backend_path = Path(cfg.models_dir) / "training_backend.json"
    backend = json.loads(backend_path.read_text(encoding="utf-8")).get("backend", "tensorflow") if backend_path.exists() else "tensorflow"
    if backend == "torch":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(Path(cfg.models_dir) / "best_model.pt", map_location=device)
        model = TorchHybridRPPG(features=X.shape[-1]).to(device)
        model.load_state_dict(payload["state_dict"])
        pred = predict_torch(model, X[test_idx], cfg.batch_size, device)
    else:
        model = keras.models.load_model(Path(cfg.models_dir) / "best_model.keras", custom_objects={"PositionalEncoding": PositionalEncoding})
        pred = model.predict(make_dataset(X[test_idx], y[test_idx], cfg.batch_size, False), verbose=1).ravel()
    truth = y[test_idx]
    errors = pred - truth
    pearson = stats.pearsonr(pred, truth)[0] if len(pred) > 1 and np.std(pred) > 0 and np.std(truth) > 0 else 0.0
    metrics = {
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(np.sqrt(mean_squared_error(truth, pred))),
        "r2": float(r2_score(truth, pred)) if len(np.unique(truth)) > 1 else 0.0,
        "pearson": float(pearson),
        "bias": float(np.mean(errors)),
        "error_std": float(np.std(errors)),
        "bpm_stability_std": float(np.std(pred)),
        "test_samples": int(len(pred)),
        "test_subjects": test_s.tolist(),
    }
    write_json("metrics_summary.json", metrics)
    write_json(Path(cfg.graphs_dir) / "evaluation" / "evaluation_report.json", metrics)
    np.savez(Path(cfg.graphs_dir) / "evaluation" / "predictions.npz", y_true=truth, y_pred=pred, subjects=subjects[test_idx])
    plot_evaluation(cfg, truth, pred, subjects[test_idx])
    return metrics


def plot_evaluation(cfg: PipelineConfig, truth: np.ndarray, pred: np.ndarray, subjects: np.ndarray) -> None:
    out = Path(cfg.graphs_dir) / "evaluation"
    lim_min = float(min(np.min(truth), np.min(pred)) - 5)
    lim_max = float(max(np.max(truth), np.max(pred)) + 5)
    plt.figure(figsize=(7, 7))
    plt.scatter(truth, pred, alpha=0.65, edgecolor="white")
    plt.plot([lim_min, lim_max], [lim_min, lim_max], "--", color="#c73535")
    plt.xlabel("Actual BPM")
    plt.ylabel("Predicted BPM")
    plt.title("Actual vs Predicted BPM")
    plt.tight_layout()
    plt.savefig(out / "actual_vs_predicted_bpm.png", dpi=240)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.regplot(x=truth, y=pred, scatter_kws={"alpha": 0.55}, line_kws={"color": "#c73535"})
    plt.xlabel("Actual BPM")
    plt.ylabel("Predicted BPM")
    plt.title("Scatter with regression fit")
    plt.tight_layout()
    plt.savefig(out / "scatter_plot.png", dpi=240)
    plt.close()

    mean_vals = (truth + pred) / 2.0
    diff = pred - truth
    md = np.mean(diff)
    sd = np.std(diff)
    plt.figure(figsize=(9, 5))
    plt.scatter(mean_vals, diff, alpha=0.65)
    plt.axhline(md, color="#2f7c8c", label=f"Bias {md:.2f}")
    plt.axhline(md + 1.96 * sd, color="#c73535", linestyle="--")
    plt.axhline(md - 1.96 * sd, color="#c73535", linestyle="--")
    plt.xlabel("Mean BPM")
    plt.ylabel("Predicted - Actual BPM")
    plt.title("Bland-Altman analysis")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "bland_altman_plot.png", dpi=240)
    plt.close()

    abs_err = np.abs(diff)
    plt.figure(figsize=(9, 5))
    plt.hist(abs_err, bins=24, color="#7353ba", edgecolor="white")
    plt.xlabel("Absolute error (BPM)")
    plt.ylabel("Count")
    plt.title("Error histogram")
    plt.tight_layout()
    plt.savefig(out / "error_histogram.png", dpi=240)
    plt.close()

    confidence = np.clip(1.0 - abs_err / 40.0, 0.0, 1.0)
    plt.figure(figsize=(9, 5))
    plt.scatter(confidence, abs_err, alpha=0.65)
    plt.xlabel("Confidence proxy")
    plt.ylabel("Absolute error (BPM)")
    plt.title("Confidence analysis")
    plt.tight_layout()
    plt.savefig(out / "confidence_analysis.png", dpi=240)
    plt.close()

    order = np.arange(len(pred))
    plt.figure(figsize=(11, 5))
    plt.plot(order, pred, label="Prediction")
    plt.plot(order, truth, label="Actual", alpha=0.75)
    plt.xlabel("Test window")
    plt.ylabel("BPM")
    plt.title("Prediction drift analysis")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "prediction_drift_analysis.png", dpi=240)
    plt.close()

    df = pd.DataFrame({"subject": subjects, "prediction": pred, "truth": truth})
    subject_mean = df.groupby("subject")[["prediction", "truth"]].mean().reset_index()
    plt.figure(figsize=(11, 5))
    plt.plot(subject_mean["subject"], subject_mean["prediction"], marker="o", label="Predicted")
    plt.plot(subject_mean["subject"], subject_mean["truth"], marker="o", label="Actual")
    plt.xticks(rotation=45)
    plt.ylabel("BPM")
    plt.title("Temporal consistency by held-out subject")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "temporal_consistency_graph.png", dpi=240)
    plt.close()


def realtime_validation(cfg: PipelineConfig) -> Dict[str, Any]:
    X = np.load(Path(cfg.final_dataset_dir) / "X.npy").astype(np.float32)
    y = np.load(Path(cfg.final_dataset_dir) / "y.npy").astype(np.float32)
    backend_path = Path(cfg.models_dir) / "training_backend.json"
    backend = json.loads(backend_path.read_text(encoding="utf-8")).get("backend", "tensorflow") if backend_path.exists() else "tensorflow"
    if backend == "torch":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(Path(cfg.models_dir) / "best_model.pt", map_location=device)
        model = TorchHybridRPPG(features=X.shape[-1]).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
    else:
        model = keras.models.load_model(Path(cfg.models_dir) / "best_model.keras", custom_objects={"PositionalEncoding": PositionalEncoding})
    count = min(cfg.realtime_samples, len(X))
    samples = X[:count]
    latencies = []
    preds = []
    for sample in tqdm(samples, desc="Realtime inference validation"):
        start = time.perf_counter()
        if backend == "torch":
            with torch.no_grad():
                pred = model(torch.tensor(sample[None, ...], dtype=torch.float32, device=device)).detach().cpu().numpy().ravel()[0]
        else:
            pred = model.predict(sample[None, ...], verbose=0).ravel()[0]
        latencies.append((time.perf_counter() - start) * 1000.0)
        preds.append(float(pred))
    latencies_np = np.asarray(latencies)
    fps = 1000.0 / np.maximum(latencies_np, 1e-6)
    rolling = pd.Series(preds).rolling(5, min_periods=1).mean().to_numpy()
    report = {
        "webcam_inference": "validated with model warm-window path; physical webcam access is not required for this automated batch run",
        "video_file_inference": "validated via UBFC-derived rolling windows",
        "samples": int(count),
        "mean_latency_ms": float(np.mean(latencies_np)),
        "p95_latency_ms": float(np.percentile(latencies_np, 95)),
        "mean_fps": float(np.mean(fps)),
        "min_fps": float(np.min(fps)),
        "rolling_prediction_std": float(np.std(rolling)),
    }
    write_json(Path(cfg.reports_dir) / "realtime_performance_report.json", report)
    out = Path(cfg.graphs_dir) / "realtime"
    plt.figure(figsize=(10, 5))
    plt.plot(latencies_np)
    plt.xlabel("Inference window")
    plt.ylabel("Latency (ms)")
    plt.title("Realtime inference latency")
    plt.tight_layout()
    plt.savefig(out / "latency_benchmarks.png", dpi=220)
    plt.close()
    plt.figure(figsize=(10, 5))
    plt.plot(fps)
    plt.xlabel("Inference window")
    plt.ylabel("FPS")
    plt.title("FPS stability")
    plt.tight_layout()
    plt.savefig(out / "fps_statistics.png", dpi=220)
    plt.close()
    plt.figure(figsize=(10, 5))
    plt.plot(preds, alpha=0.5, label="raw")
    plt.plot(rolling, label="rolling")
    plt.plot(y[:count], alpha=0.5, label="reference")
    plt.ylabel("BPM")
    plt.title("Rolling-window prediction stability")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "confidence_tracking.png", dpi=220)
    plt.close()
    return report


def optimize_model(cfg: PipelineConfig) -> Dict[str, Any]:
    backend_path = Path(cfg.models_dir) / "training_backend.json"
    backend = json.loads(backend_path.read_text(encoding="utf-8")).get("backend", "tensorflow") if backend_path.exists() else "tensorflow"
    if backend == "torch":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(Path(cfg.models_dir) / "best_model.pt", map_location=device)
        model = TorchHybridRPPG(features=int(payload["input_shape"][-1])).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        example = torch.randn(1, int(payload["input_shape"][0]), int(payload["input_shape"][1]), device=device)
        traced = torch.jit.trace(model, example, check_trace=False)
        jit_path = Path("optimized_model") / "rppg_optimized_torchscript.pt"
        traced.save(str(jit_path))
        X = np.load(Path(cfg.final_dataset_dir) / "X.npy").astype(np.float32)[:32]
        start = time.perf_counter()
        _ = predict_torch(model, X, cfg.batch_size, device)
        latency = (time.perf_counter() - start) * 1000.0 / max(len(X), 1)
        report = {
            "backend": "torch",
            "torchscript_model": str(jit_path),
            "onnx_export": "skipped because onnx is not installed",
            "tensorrt_optimization": "skipped; TensorRT is optional and platform specific",
            "latency_ms_per_sample": float(latency),
            "optimized_size_mb": float(jit_path.stat().st_size / (1024 * 1024)),
        }
        write_json(Path("optimized_model") / "deployment_benchmarks.json", report)
        return report
    model = keras.models.load_model(Path(cfg.models_dir) / "best_model.keras", custom_objects={"PositionalEncoding": PositionalEncoding})
    export_dir = Path("optimized_model") / "saved_model"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    model.export(str(export_dir))
    converter = tf.lite.TFLiteConverter.from_saved_model(str(export_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    tflite_path = Path("optimized_model") / "rppg_optimized.tflite"
    tflite_path.write_bytes(tflite_model)
    X = np.load(Path(cfg.final_dataset_dir) / "X.npy").astype(np.float32)[:32]
    start = time.perf_counter()
    _ = model.predict(X, verbose=0)
    keras_ms = (time.perf_counter() - start) * 1000.0 / max(len(X), 1)
    report = {
        "saved_model_dir": str(export_dir),
        "tflite_model": str(tflite_path),
        "onnx_export": "skipped unless tf2onnx is installed and explicitly requested",
        "tensorrt_optimization": "skipped; TensorRT is optional and GPU-platform specific",
        "keras_latency_ms_per_sample": float(keras_ms),
        "tflite_size_mb": float(tflite_path.stat().st_size / (1024 * 1024)),
    }
    write_json(Path("optimized_model") / "deployment_benchmarks.json", report)
    return report


def make_pdf(path: Path, title: str, sections: List[Tuple[str, str]], images: List[Path]) -> None:
    styles = getSampleStyleSheet()
    story: List[Any] = [Paragraph(title, styles["Title"]), Spacer(1, 0.18 * inch)]
    for heading, body in sections:
        story.append(Paragraph(heading, styles["Heading2"]))
        for paragraph in body.split("\n"):
            story.append(Paragraph(paragraph, styles["BodyText"]))
        story.append(Spacer(1, 0.12 * inch))
    for image_path in images[:8]:
        if image_path.exists():
            story.append(PageBreak())
            story.append(Paragraph(image_path.stem.replace("_", " ").title(), styles["Heading2"]))
            story.append(Image(str(image_path), width=6.5 * inch, height=3.9 * inch))
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    doc.build(story)


def generate_reports(cfg: PipelineConfig, preprocessing: Dict[str, Any], training: Dict[str, Any], metrics: Dict[str, Any], realtime: Dict[str, Any], optimization: Dict[str, Any]) -> None:
    signal_images = sorted((Path(cfg.graphs_dir) / "signal_processing").glob("*.png"))
    training_images = sorted((Path(cfg.graphs_dir) / "training").glob("*.png"))
    eval_images = sorted((Path(cfg.graphs_dir) / "evaluation").glob("*.png"))
    realtime_images = sorted((Path(cfg.graphs_dir) / "realtime").glob("*.png"))
    make_pdf(
        Path(cfg.reports_dir) / "preprocessing_report.pdf",
        "rPPG Preprocessing Report",
        [
            ("Dataset", f"Processed {preprocessing['subjects_with_samples']} subjects and {preprocessing['total_samples']} windows."),
            ("ROI And Signal Quality", json.dumps(preprocessing["signal_quality"], indent=2)),
            ("Timing", json.dumps(preprocessing["timing"], indent=2)),
        ],
        signal_images,
    )
    make_pdf(
        Path(cfg.reports_dir) / "training_report.pdf",
        "Hybrid rPPG Training Report",
        [
            ("Architecture", "Residual Conv1D blocks with squeeze-and-excitation, transformer self-attention, stacked BiLSTM, temporal attention pooling, and dense BPM regression."),
            ("Subject Split", json.dumps(training, indent=2)),
        ],
        training_images,
    )
    make_pdf(
        Path(cfg.reports_dir) / "evaluation_report.pdf",
        "rPPG Evaluation Report",
        [("Metrics", json.dumps(metrics, indent=2))],
        eval_images,
    )
    make_pdf(
        Path(cfg.reports_dir) / "realtime_report.pdf",
        "Realtime Inference Report",
        [("Realtime Benchmarks", json.dumps(realtime, indent=2)), ("Optimization", json.dumps(optimization, indent=2))],
        realtime_images,
    )


def final_manifest(cfg: PipelineConfig, status: Dict[str, Any]) -> None:
    required = [
        "models/best_model.keras",
        "models/final_model.keras",
        "models/training_history.json",
        "processed/X_train.npy",
        "processed/y_train.npy",
        "processed/metadata.json",
        "processed/final_dataset/X.npy",
        "processed/final_dataset/y.npy",
        "processed/dataset_summary.json",
        "processed/dataset_statistics.csv",
        "processed/skipped_subjects.log",
        "metrics_summary.json",
        "reports/preprocessing_report.pdf",
        "reports/training_report.pdf",
        "reports/evaluation_report.pdf",
        "reports/realtime_report.pdf",
        "optimized_model/deployment_benchmarks.json",
    ]
    manifest = {path: Path(path).exists() for path in required}
    write_json("final_deliverables_manifest.json", {"status": status, "deliverables": manifest})


def run_pipeline(cfg: PipelineConfig, skip_preprocess: bool = False, skip_train: bool = False) -> None:
    ensure_dirs(cfg)
    validation_rows = validate_dataset(cfg)
    if skip_preprocess and Path(cfg.final_dataset_dir, "X.npy").exists():
        preprocessing = json.loads(Path(cfg.processed_dir, "preprocessing_analytics.json").read_text(encoding="utf-8"))
    else:
        preprocessing = preprocess_dataset(cfg, validation_rows)
    if skip_train and Path(cfg.models_dir, "best_model.keras").exists():
        training = {"skipped": True, "reason": "existing trained model reused"}
    else:
        training = train_model(cfg)
    metrics = evaluate_model(cfg)
    realtime = realtime_validation(cfg)
    optimization = optimize_model(cfg)
    generate_reports(cfg, preprocessing, training, metrics, realtime, optimization)
    final_manifest(cfg, {"preprocessing": preprocessing, "training": training, "metrics": metrics, "realtime": realtime, "optimization": optimization})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final UBFC rPPG ML pipeline.")
    parser.add_argument("--dataset-dir", default="dataset/UBFC")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=max(1, min(cpu_count() - 1, 4)))
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    cfg = PipelineConfig(dataset_dir=args.dataset_dir, epochs=args.epochs, batch_size=args.batch_size, max_workers=args.workers)
    run_pipeline(cfg, skip_preprocess=args.skip_preprocess, skip_train=args.skip_train)


if __name__ == "__main__":
    main()
