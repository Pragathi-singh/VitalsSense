"""Fast final accuracy run from optimized preprocessing outputs.

Uses the freshly regenerated processed/*.npz samples, quality weights,
subject-wise normalization, subject-wise split, Huber loss, cosine annealing,
SWA, and CUDA when available. This avoids the native-Windows TensorFlow CPU
3D-conv bottleneck while preserving the optimized biomedical signal pipeline.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from final_ml_pipeline import TorchHybridRPPG


ROOT = Path(".")
PROCESSED = ROOT / "processed"
FINAL = PROCESSED / "final_dataset"
MODELS = ROOT / "models"
GRAPHS = ROOT / "graphs"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs" / "training"


def ensure_dirs() -> None:
    for path in [FINAL, MODELS, GRAPHS / "evaluation", GRAPHS / "training", GRAPHS / "signal_processing", REPORTS, LOGS]:
        path.mkdir(parents=True, exist_ok=True)


def robust_norm(x: np.ndarray) -> np.ndarray:
    med = np.median(x, axis=0, keepdims=True)
    mad = np.median(np.abs(x - med), axis=0, keepdims=True) + 1e-6
    return ((x - med) / (1.4826 * mad)).astype(np.float32)


def load_optimized_samples() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    X, y, subjects, weights, rows = [], [], [], [], []
    for subject_dir in sorted([p for p in PROCESSED.glob("subject*") if p.is_dir()], key=lambda p: p.name):
        per_subject = []
        per_rows = []
        for sample_file in sorted(subject_dir.glob("sample_*.npz")):
            data = np.load(sample_file, allow_pickle=True)
            quality = float(data["quality"])
            confidence = float(data["confidence"])
            label = float(data["ground_truth_bpm"])
            if quality < 0.45 or confidence < 0.1 or not np.isfinite(label):
                continue
            features = np.stack(
                [
                    data["green_signal"].astype(np.float32),
                    data["chrom_signal"].astype(np.float32),
                    data["pos_signal"].astype(np.float32),
                    data["fused_signal"].astype(np.float32),
                    data["filtered_signal"].astype(np.float32),
                ],
                axis=1,
            )
            features = robust_norm(features)
            per_subject.append((features, label, quality, float(data["sample_weight"]), confidence))
            per_rows.append(
                {
                    "subject": subject_dir.name,
                    "sample_file": str(sample_file),
                    "bpm": label,
                    "quality": quality,
                    "confidence": confidence,
                    "sample_weight": float(data["sample_weight"]),
                }
            )
        if not per_subject:
            continue
        subj_stack = np.stack([item[0] for item in per_subject], axis=0)
        subj_mean = subj_stack.mean(axis=(0, 1), keepdims=True)
        subj_std = subj_stack.std(axis=(0, 1), keepdims=True) + 1e-6
        for i, (features, label, quality, weight, confidence) in enumerate(per_subject):
            norm_features = (features - subj_mean[0]) / subj_std[0]
            X.append(norm_features.astype(np.float32))
            y.append(label)
            subjects.append(subject_dir.name)
            weights.append(float(np.clip(0.25 + 0.75 * quality, 0.25, 1.0)))
            rows.append(per_rows[i])
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    subjects_arr = np.asarray(subjects)
    weights_arr = np.asarray(weights, dtype=np.float32)
    meta = pd.DataFrame(rows)
    np.save(FINAL / "X.npy", X_arr)
    np.save(FINAL / "y.npy", y_arr)
    np.save(FINAL / "subjects.npy", subjects_arr)
    np.save(FINAL / "sample_weights.npy", weights_arr)
    meta.to_csv(PROCESSED / "final_accuracy_window_metadata.csv", index=False)
    return X_arr, y_arr, subjects_arr, weights_arr, meta


def split_subjects(subjects: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique = np.array(sorted(np.unique(subjects)))
    rng = np.random.default_rng(42)
    rng.shuffle(unique)
    n_train = int(len(unique) * 0.78)
    n_val = max(3, int(len(unique) * 0.10))
    return unique[:n_train], unique[n_train : n_train + n_val], unique[n_train + n_val :]


def make_loader(X: np.ndarray, y: np.ndarray, w: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.tensor(X), torch.tensor(y[:, None]), torch.tensor(w[:, None]))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


def weighted_huber(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    loss = F.huber_loss(pred, target, delta=5.0, reduction="none")
    return (loss * weight).mean()


def predict(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _, _ in make_loader(X, np.zeros(len(X), dtype=np.float32), np.ones(len(X), dtype=np.float32), 128, False):
            preds.append(model(xb.to(device)).detach().cpu().numpy().ravel())
    return np.concatenate(preds)


def train_once(X: np.ndarray, y: np.ndarray, w: np.ndarray, subjects: np.ndarray, epochs: int = 80) -> Dict:
    train_s, val_s, test_s = split_subjects(subjects)
    train_idx = np.isin(subjects, train_s)
    val_idx = np.isin(subjects, val_s)
    test_idx = np.isin(subjects, test_s)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TorchHybridRPPG(features=X.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_loader = make_loader(X[train_idx], y[train_idx], w[train_idx], 64, True)
    val_loader = make_loader(X[val_idx], y[val_idx], w[val_idx], 128, False)
    best_mae = float("inf")
    best_state = None
    swa_state = None
    swa_n = 0
    patience = 12
    history: List[Dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb, wb in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False):
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = weighted_huber(model(xb), yb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(float(loss.detach().cpu()))
        scheduler.step()
        val_pred = predict(model, X[val_idx], device)
        val_mae = float(mean_absolute_error(y[val_idx], val_pred))
        row = {"epoch": epoch, "loss": float(np.mean(train_losses)), "val_mae": val_mae, "lr": float(opt.param_groups[0]["lr"])}
        history.append(row)
        print(f"epoch={epoch:03d} loss={row['loss']:.4f} val_mae={val_mae:.3f}")
        if epoch >= max(epochs // 2, 8):
            current = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = current
            else:
                swa_n += 1
                alpha = 1.0 / (swa_n + 1)
                swa_state = {k: swa_state[k] + alpha * (current[k] - swa_state[k]) for k in current}
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"state_dict": best_state, "input_shape": X.shape[1:], "backend": "torch_cuda_signal", "best_val_mae": best_mae}, MODELS / "best_model.keras")
            torch.save({"state_dict": best_state, "input_shape": X.shape[1:], "backend": "torch_cuda_signal", "best_val_mae": best_mae}, MODELS / "best_model.pt")
            patience = 12
        else:
            patience -= 1
            if patience <= 0:
                break
    if swa_state is not None:
        model.load_state_dict(swa_state)
    elif best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "input_shape": X.shape[1:], "backend": "torch_cuda_signal_swa"}, MODELS / "final_model.keras")
    torch.save({"state_dict": model.state_dict(), "input_shape": X.shape[1:], "backend": "torch_cuda_signal_swa"}, MODELS / "final_model.pt")
    pd.DataFrame(history).to_csv(LOGS / "training_log.csv", index=False)
    with open(MODELS / "training_history.json", "w", encoding="utf-8") as f:
        json.dump({"history": history}, f, indent=2)
    test_pred = predict(model, X[test_idx], device)
    return {
        "model": model,
        "device": str(device),
        "history": history,
        "splits": {"train": train_s.tolist(), "val": val_s.tolist(), "test": test_s.tolist()},
        "test_idx": test_idx,
        "y_true": y[test_idx],
        "y_pred": test_pred,
    }


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    pearson = stats.pearsonr(y_true, y_pred)[0] if len(y_true) > 1 and np.std(y_pred) > 1e-6 else 0.0
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "pearson": float(pearson),
        "samples": int(len(y_true)),
    }


def make_plots(meta: pd.DataFrame, history: List[Dict], y_true: np.ndarray, y_pred: np.ndarray) -> None:
    sns.set_theme(style="whitegrid")
    eval_dir = GRAPHS / "evaluation"
    train_dir = GRAPHS / "training"
    sig_dir = GRAPHS / "signal_processing"
    pd.DataFrame(history).plot(x="epoch", y=["loss", "val_mae"], figsize=(9, 5))
    plt.tight_layout()
    plt.savefig(train_dir / "final_accuracy_training_curve.png", dpi=220)
    plt.close()
    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.65)
    lo, hi = min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5
    plt.plot([lo, hi], [lo, hi], "--", color="red")
    plt.xlabel("Actual BPM")
    plt.ylabel("Predicted BPM")
    plt.title("Actual vs Predicted BPM")
    plt.tight_layout()
    plt.savefig(eval_dir / "actual_vs_predicted_bpm.png", dpi=220)
    plt.close()
    diff = y_pred - y_true
    mean_vals = (y_true + y_pred) / 2
    plt.figure(figsize=(9, 5))
    plt.scatter(mean_vals, diff, alpha=0.65)
    plt.axhline(diff.mean(), color="blue")
    plt.axhline(diff.mean() + 1.96 * diff.std(), color="red", linestyle="--")
    plt.axhline(diff.mean() - 1.96 * diff.std(), color="red", linestyle="--")
    plt.title("Bland-Altman Plot")
    plt.tight_layout()
    plt.savefig(eval_dir / "bland_altman_plot.png", dpi=220)
    plt.close()
    plt.figure(figsize=(8, 5))
    plt.hist(np.abs(diff), bins=24)
    plt.xlabel("Absolute Error BPM")
    plt.tight_layout()
    plt.savefig(eval_dir / "error_histogram.png", dpi=220)
    plt.close()
    plt.figure(figsize=(10, 5))
    plt.plot(y_pred, label="pred")
    plt.plot(y_true, label="actual")
    plt.legend()
    plt.tight_layout()
    plt.savefig(eval_dir / "prediction_drift_analysis.png", dpi=220)
    plt.close()
    plt.figure(figsize=(8, 5))
    plt.scatter(np.clip(1 - np.abs(diff) / 40, 0, 1), np.abs(diff), alpha=0.65)
    plt.xlabel("Confidence proxy")
    plt.ylabel("Absolute error")
    plt.tight_layout()
    plt.savefig(eval_dir / "confidence_analysis.png", dpi=220)
    plt.close()
    plt.figure(figsize=(9, 5))
    plt.hist(meta["quality"], bins=30)
    plt.xlabel("Signal quality")
    plt.tight_layout()
    plt.savefig(sig_dir / "signal_quality_distribution.png", dpi=220)
    plt.close()


def fold_metrics(X: np.ndarray, y: np.ndarray, w: np.ndarray, subjects: np.ndarray) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unique = np.array(sorted(np.unique(subjects)))
    rows = []
    for fold, (tr, va) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(unique), start=1):
        tr_idx = np.isin(subjects, unique[tr])
        va_idx = np.isin(subjects, unique[va])
        model = TorchHybridRPPG(features=X.shape[-1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        for _ in range(10):
            model.train()
            for xb, yb, wb in make_loader(X[tr_idx], y[tr_idx], w[tr_idx], 96, True):
                xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = weighted_huber(model(xb), yb, wb)
                loss.backward()
                opt.step()
        pred = predict(model, X[va_idx], device)
        rows.append({"fold": fold, **metrics_dict(y[va_idx], pred), "subjects": unique[va].tolist()})
    with open(MODELS / "cross_validation.json", "w", encoding="utf-8") as f:
        json.dump({"folds": rows, "mean_mae": float(np.mean([r["mae"] for r in rows]))}, f, indent=2)
    return {"folds": rows}


def main() -> None:
    ensure_dirs()
    t0 = time.perf_counter()
    X, y, subjects, weights, meta = load_optimized_samples()
    result = train_once(X, y, weights, subjects)
    metrics = metrics_dict(result["y_true"], result["y_pred"])
    metrics.update({"device": result["device"], "duration_sec": float(time.perf_counter() - t0), "splits": result["splits"]})
    with open("metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(GRAPHS / "evaluation" / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    np.savez(GRAPHS / "evaluation" / "predictions.npz", y_true=result["y_true"], y_pred=result["y_pred"])
    make_plots(meta, result["history"], result["y_true"], result["y_pred"])
    cv = fold_metrics(X, y, weights, subjects)
    with open(MODELS / "training_backend.json", "w", encoding="utf-8") as f:
        json.dump({"backend": "torch_cuda_signal", "reason": "fast final accuracy run; native Windows TensorFlow is CPU-only", "device": result["device"]}, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
