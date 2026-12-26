#!/usr/bin/env python3
"""
TRUEPIXEL — Phase 3 & 4: CIFAKE AI-Generated Image Detector Training & Evaluation.

- Native 32x32 CifakeResNet32 (preserves fine spatial detail; does NOT blindly upscale to 224x224).
- Strictly preserves the official CIFAKE test set for FINAL evaluation only.
- Carves a stratified validation split from the official training set for early stopping,
  checkpoint selection, and validation-only Temperature Scaling calibration.
- Label mapping: 0 = real (REAL), 1 = ai_generated (FAKE).
- Produces metrics JSON, confusion matrix, training curves, reliability diagram, and report.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import DATASETS_DIR, REPORTS_DIR, SAMPLES_DIR, TRAINED_MODELS_DIR
from backend.models.cifake_arch import CifakeResNet32

CIFAKE_DIR = DATASETS_DIR / "CIFAKE"
MODEL_OUT = TRAINED_MODELS_DIR / "cifake_aigen_best.pt"
TEMP_CAL_OUT = TRAINED_MODELS_DIR / "cifake_temperature_calibration.json"
METRICS_OUT = REPORTS_DIR / "cifake_metrics.json"
REPORT_MD_OUT = REPORTS_DIR / "CIFAKE_MODEL_EVALUATION.md"

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_splits(root: Path) -> dict[str, dict[str, Path]]:
    found: dict[str, dict[str, Path]] = {"train": {}, "test": {}}
    for dirpath, dirnames, _ in os.walk(root):
        dp = Path(dirpath)
        ln = dp.name.lower()
        if ln in ("train", "test"):
            for d in dirnames:
                dl = d.lower()
                if dl in ("real", "fake"):
                    found[ln][d.upper()] = dp / d
    return found


def preload_split_to_memory(folder_real: Path, folder_fake: Path, limit_per_class: int | None = None, seed: int = 42):
    """Preload tiny 32x32 uint8 RGB tensors into RAM for blazing-fast CPU training."""
    rng = random.Random(seed)
    reals = sorted(p for p in folder_real.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
    fakes = sorted(p for p in folder_fake.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
    if limit_per_class is not None:
        rng.shuffle(reals)
        rng.shuffle(fakes)
        reals = reals[:limit_per_class]
        fakes = fakes[:limit_per_class]

    imgs = []
    labels = []
    paths = []
    for p, y in [(p, 0) for p in reals] + [(p, 1) for p in fakes]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (32, 32):
                rgb = rgb.resize((32, 32), Image.Resampling.BILINEAR)
            imgs.append(np.asarray(rgb, dtype=np.uint8))
            labels.append(y)
            paths.append(str(p))
    return np.stack(imgs, axis=0), np.array(labels, dtype=np.int64), paths


class MemoryImageDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        im = Image.fromarray(self.images[idx])
        return self.transform(im), int(self.labels[idx])


def compute_channel_stats(images: np.ndarray) -> tuple[list[float], list[float]]:
    arr = images.astype(np.float32) / 255.0
    mean = arr.mean(axis=(0, 1, 2)).tolist()
    std = arr.std(axis=(0, 1, 2)).tolist()
    return [round(x, 4) for x in mean], [round(x, 4) for x in std]


def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for xb, yb in loader:
            lg = model(xb.to(device)).cpu().numpy()
            all_logits.append(lg)
            all_y.append(yb.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_y, axis=0)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": 0, "mean_conf": None, "frac_pos": None})
            continue
        mc = float(y_prob[mask].mean())
        fp = float(y_true[mask].mean())
        ece += (cnt / n) * abs(fp - mc)
        bins.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": cnt, "mean_conf": round(mc, 4), "frac_pos": round(fp, 4)})
    return float(ece), bins


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    tl = torch.tensor(val_logits, dtype=torch.float32)
    ty = torch.tensor(val_y, dtype=torch.long)
    res = minimize_scalar(lambda t: float(F.cross_entropy(tl / t, ty).item()), bounds=(0.3, 10.0), method="bounded")
    return float(res.x)


def eval_metrics_from_probs(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.5) -> dict:
    y_pred = (y_prob >= thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_ai_generated": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_ai_generated": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_ai_generated": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "precision_real": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "recall_real": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "f1_real": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "sample_count": int(len(y_true)),
    }


def save_cifake_demo_samples(test_paths: list[str], test_y: np.ndarray) -> list[dict]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    manifest_p = SAMPLES_DIR / "manifest.json"
    existing = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else []
    # Remove any old cifake entries
    existing = [x for x in existing if not str(x.get("id", "")).startswith("cifake_")]
    for cls_y, tag, label in ((0, "real", "real"), (1, "fake", "ai_generated")):
        idxs = [i for i, y in enumerate(test_y) if y == cls_y][:2]
        for k, idx in enumerate(idxs, start=1):
            src = Path(test_paths[idx])
            out = SAMPLES_DIR / f"cifake_{tag}_{k}.png"
            with Image.open(src) as im:
                im.convert("RGB").save(out, format="PNG")
            entry = {
                "id": f"cifake_{tag}_{k}",
                "filename": out.name,
                "true_label": label,
                "source": "CIFAKE official test split (32x32)",
                "has_gt_mask": False,
            }
            existing.append(entry)
            saved.append(entry)
    manifest_p.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=15000, help="Images/class from official train (50k available)")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CIFAKE-TRAIN] device={device} | arch=CifakeResNet32 (native 32x32) | train_per_class={args.train_per_class} | epochs={args.epochs}")

    splits = find_splits(CIFAKE_DIR)
    print("[LOAD] Preloading official CIFAKE train subset into RAM...")
    tr_imgs, tr_y, _ = preload_split_to_memory(splits["train"]["REAL"], splits["train"]["FAKE"], limit_per_class=args.train_per_class, seed=args.seed)
    print(f"  Loaded train pool: {tr_imgs.shape} (real={(tr_y==0).sum()}, fake={(tr_y==1).sum()})")

    # Stratified 85/15 split STRICTLY inside official train set
    rng = np.random.default_rng(args.seed)
    idx_r = np.where(tr_y == 0)[0]
    idx_f = np.where(tr_y == 1)[0]
    rng.shuffle(idx_r)
    rng.shuffle(idx_f)
    nv_r = int(len(idx_r) * 0.15)
    nv_f = int(len(idx_f) * 0.15)
    val_idx = np.concatenate([idx_r[:nv_r], idx_f[:nv_f]])
    trn_idx = np.concatenate([idx_r[nv_r:], idx_f[nv_f:]])
    rng.shuffle(trn_idx)

    X_train, y_train = tr_imgs[trn_idx], tr_y[trn_idx]
    X_val, y_val = tr_imgs[val_idx], tr_y[val_idx]

    # Normalization stats computed STRICTLY from training split only!
    ch_mean, ch_std = compute_channel_stats(X_train)
    print(f"  Split: train={len(y_train):,} | val={len(y_val):,} | train_mean={ch_mean} | train_std={ch_std}")

    # Load FULL official test set (kept 100% untouched until final evaluation!)
    print("[LOAD] Loading FULL official CIFAKE test set (held out)...")
    X_test, y_test, test_paths = preload_split_to_memory(splits["test"]["REAL"], splits["test"]["FAKE"], limit_per_class=None, seed=args.seed)
    print(f"  Loaded official test set: {X_test.shape} (real={(y_test==0).sum()}, fake={(y_test==1).sum()})")

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        transforms.ToTensor(),
        transforms.Normalize(mean=ch_mean, std=ch_std),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=ch_mean, std=ch_std),
    ])

    train_loader = DataLoader(MemoryImageDataset(X_train, y_train, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(MemoryImageDataset(X_val, y_val, eval_tf), batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(MemoryImageDataset(X_test, y_test, eval_tf), batch_size=256, shuffle=False, num_workers=0)

    model = CifakeResNet32(num_classes=2, base_channels=32, dropout=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sum, n_b, correct_tr, total_tr = 0.0, 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            lg = model(xb)
            loss = criterion(lg, yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            n_b += 1
            correct_tr += int((lg.argmax(dim=1) == yb).sum().item())
            total_tr += int(len(yb))
        scheduler.step()

        v_lg, v_y = predict_logits(model, val_loader, device)
        v_loss = float(F.cross_entropy(torch.tensor(v_lg), torch.tensor(v_y)).item())
        v_prob = torch.softmax(torch.tensor(v_lg), dim=1)[:, 1].numpy()
        v_m = eval_metrics_from_probs(v_y, v_prob, 0.5)
        tr_loss = round(loss_sum / max(1, n_b), 4)
        tr_acc = round(correct_tr / max(1, total_tr), 4)
        ep_sec = round(time.time() - ep_t0, 1)

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": round(v_loss, 4),
            "val_acc": v_m["accuracy"],
            "val_f1": v_m["f1_ai_generated"],
            "val_auc": v_m["roc_auc"],
            "epoch_seconds": ep_sec,
        })
        print(f"  Ep {epoch:2d}/{args.epochs} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | val_loss={v_loss:.4f} val_acc={v_m['accuracy']:.4f} val_f1={v_m['f1_ai_generated']:.4f} | {ep_sec}s", flush=True)

        if v_loss < best_val_loss - 1e-4:
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  [EARLY STOP] No val_loss improvement for {args.patience} epochs.")
                break

    total_time = round(time.time() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()

    # Validation-only Temperature Scaling (NEVER touches test set!)
    val_lg, val_y_arr = predict_logits(model, val_loader, device)
    val_probs_raw = torch.softmax(torch.tensor(val_lg), dim=1)[:, 1].numpy()
    temp_T = fit_temperature(val_lg, val_y_arr)
    val_probs_cal = torch.softmax(torch.tensor(val_lg) / temp_T, dim=1)[:, 1].numpy()
    val_ece_raw, _ = compute_ece(val_y_arr, val_probs_raw, 10)
    val_ece_cal, _ = compute_ece(val_y_arr, val_probs_cal, 10)

    # Final ONE-TIME evaluation on FULL official held-out test set
    print("[FINAL EVAL] Evaluating on FULL official held-out CIFAKE test set...")
    test_lg, test_y_arr = predict_logits(model, test_loader, device)
    test_probs_raw = torch.softmax(torch.tensor(test_lg), dim=1)[:, 1].numpy()
    test_probs_cal = torch.softmax(torch.tensor(test_lg) / temp_T, dim=1)[:, 1].numpy()

    raw_metrics = eval_metrics_from_probs(test_y_arr, test_probs_raw, 0.5)
    raw_brier = float(brier_score_loss(test_y_arr, test_probs_raw))
    raw_ece, raw_bins = compute_ece(test_y_arr, test_probs_raw, 10)
    raw_nll = float(log_loss(test_y_arr, np.clip(test_probs_raw, 1e-7, 1 - 1e-7)))

    cal_metrics = eval_metrics_from_probs(test_y_arr, test_probs_cal, 0.5)
    cal_brier = float(brier_score_loss(test_y_arr, test_probs_cal))
    cal_ece, cal_bins = compute_ece(test_y_arr, test_probs_cal, 10)
    cal_nll = float(log_loss(test_y_arr, np.clip(test_probs_cal, 1e-7, 1 - 1e-7)))

    print(f"  OFFICIAL TEST (raw, n={len(test_y_arr):,}): acc={raw_metrics['accuracy']} f1={raw_metrics['f1_ai_generated']} auc={raw_metrics['roc_auc']} ECE={raw_ece:.4f} Brier={raw_brier:.4f}")
    print(f"  OFFICIAL TEST (val-T={temp_T:.3f}): ECE={cal_ece:.4f} Brier={cal_brier:.4f} NLL={cal_nll:.4f}")

    model_version = f"cifake-resnet32-v1-{datetime.now(timezone.utc).strftime('%Y%m%d')}"
    TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": "cifake_resnet32",
        "img_size": 32,
        "base_channels": 32,
        "num_params": n_params,
        "class_names": ["real", "ai_generated"],
        "label_mapping": {"0": "real (REAL)", "1": "ai_generated (FAKE)"},
        "norm_mean": ch_mean,
        "norm_std": ch_std,
        "model_version": model_version,
        "dataset": "CIFAKE (32x32)",
        "state_dict": best_state,
    }, MODEL_OUT)

    cal_payload = {
        "method": "temperature_scaling",
        "fit_split": "validation_only_from_official_train",
        "test_set_used": False,
        "temperature_T": round(temp_T, 4),
        "val_ece_before": round(val_ece_raw, 4),
        "val_ece_after": round(val_ece_cal, 4),
        "test_ece_before": round(raw_ece, 4),
        "test_ece_after": round(cal_ece, 4),
        "test_brier_before": round(raw_brier, 4),
        "test_brier_after": round(cal_brier, 4),
        "test_nll_before": round(raw_nll, 4),
        "test_nll_after": round(cal_nll, 4),
        "fitted_at": datetime.now(timezone.utc).isoformat(),
    }
    TEMP_CAL_OUT.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

    # Generate visualizations
    plt.style.use("dark_background")

    # 1. Confusion matrix
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    cm = np.array(raw_metrics["confusion_matrix"])
    ax.imshow(cm, cmap="cool", vmin=0, vmax=cm.max())
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred REAL (0)", "Pred AI-GEN (1)"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True REAL (0)", "True AI-GEN (1)"])
    for r in range(2):
        for c in range(2):
            ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center", fontsize=17, fontweight="bold",
                    color="#06070B" if cm[r, c] > cm.max() * 0.45 else "white")
    ax.set_title(f"CIFAKE Official Test Confusion Matrix (n={len(test_y_arr):,})\nAcc={raw_metrics['accuracy']*100:.2f}% | F1={raw_metrics['f1_ai_generated']*100:.2f}% | AUC={raw_metrics['roc_auc']:.4f}", fontsize=10.5, pad=10)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "cifake_confusion_matrix.png", dpi=150, facecolor="#0B0D14")
    plt.close(fig)

    # 2. Training & validation curves
    eps = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(eps, [h["train_loss"] for h in history], "o-", color="#A78BFA", label="Train Loss")
    axes[0].plot(eps, [h["val_loss"] for h in history], "s-", color="#06B6D4", label="Val Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-Entropy Loss"); axes[0].set_title("Loss Curves"); axes[0].grid(alpha=0.2); axes[0].legend()
    axes[1].plot(eps, [h["train_acc"] for h in history], "o-", color="#A78BFA", label="Train Acc")
    axes[1].plot(eps, [h["val_acc"] for h in history], "s-", color="#10B981", label="Val Acc")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy"); axes[1].set_title("Accuracy Curves"); axes[1].grid(alpha=0.2); axes[1].legend()
    fig.suptitle(f"CIFAKE ResNet32 Training History ({len(y_train):,} train / {len(y_val):,} val)", fontsize=12, fontweight="bold", color="#22D3EE")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "cifake_training_curves.png", dpi=150, facecolor="#0B0D14")
    plt.close(fig)

    # 3. Reliability diagram
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, bins_arr, label, ece_v, brier_v, col in [
        (axes[0], raw_bins, "Raw Softmax (T=1.0)", raw_ece, raw_brier, "#F43F5E"),
        (axes[1], cal_bins, f"Val-Calibrated (T={temp_T:.2f})", cal_ece, cal_brier, "#06B6D4"),
    ]:
        ax.plot([0, 1], [0, 1], "--", color="#64748B", label="Perfect calibration")
        xs = [b["mean_conf"] for b in bins_arr if b["count"] > 0]
        ys = [b["frac_pos"] for b in bins_arr if b["count"] > 0]
        ax.bar(xs, ys, width=0.075, alpha=0.45, color=col, edgecolor=col)
        ax.plot(xs, ys, "o-", color=col, linewidth=2, label="Empirical AI-gen frac")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.18)
        ax.set_xlabel("Predicted P(ai_generated)"); ax.set_ylabel("Empirical Fraction FAKE")
        ax.set_title(f"{label}\nECE={ece_v:.4f} | Brier={brier_v:.4f}")
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("CIFAKE Official Test Reliability Diagram", fontsize=12, fontweight="bold", color="#A78BFA")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "cifake_reliability_diagram.png", dpi=150, facecolor="#0B0D14")
    plt.close(fig)

    demo_entries = save_cifake_demo_samples(test_paths, test_y_arr)

    metrics_payload = {
        "model_version": model_version,
        "architecture": "cifake_resnet32 (native 32x32 residual CNN)",
        "num_params": n_params,
        "input_resolution": "32x32",
        "label_mapping": {"0": "real", "1": "ai_generated"},
        "norm_mean": ch_mean,
        "norm_std": ch_std,
        "seed": args.seed,
        "device": str(device),
        "training_seconds": total_time,
        "epochs_completed": len(history),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_split": {
            "dataset": "CIFAKE",
            "train_count": int(len(y_train)),
            "val_count": int(len(y_val)),
            "official_test_count": int(len(y_test)),
            "train_per_class_pool": args.train_per_class,
            "official_test_untouched": True,
        },
        "training_history": history,
        "test_metrics": raw_metrics,
        "calibration": cal_payload,
        "calibrated_test_metrics_th05": cal_metrics,
        "demo_samples": demo_entries,
        "limitations": [
            "Trained exclusively on 32x32 px CIFAKE images (CIFAR-10 real vs Stable Diffusion v1.4 fake).",
            "Does NOT establish accuracy on modern high-resolution AI generators (Midjourney, Flux, DALL-E 3, Imagen, Sora).",
            "Downscaling high-resolution user uploads to 32x32 discards crucial fine-grained synthesis and camera-noise artifacts.",
            "Do NOT interpret a CIFAKE prediction as equivalent to real-world deepfake provenance.",
        ],
    }
    METRICS_OUT.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    md = [
        "# TRUEPIXEL — CIFAKE AI-Generated Image Detector Evaluation",
        "",
        f"- **Model Version**: `{model_version}`",
        f"- **Architecture**: `CifakeResNet32` (native `32×32` input, `{n_params:,}` params — NO blind 224×224 upscaling)",
        f"- **Checkpoint**: `trained_models/cifake_aigen_best.pt`",
        f"- **Training Time**: `{total_time}s` ({len(history)} epochs on `{device}`)",
        f"- **Split Hygiene**: Stratified `train={len(y_train):,}` / `val={len(y_val):,}` carved strictly from official train set; official test set (`n={len(y_test):,}`) held out exclusively for final evaluation.",
        f"- **Label Mapping**: `0 = real` (`REAL`), `1 = ai_generated` (`FAKE`)",
        "",
        "## Official Held-Out Test Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| **Accuracy** | `{raw_metrics['accuracy']:.4f}` |",
        f"| **Precision (`ai_generated`)** | `{raw_metrics['precision_ai_generated']:.4f}` |",
        f"| **Recall (`ai_generated`)** | `{raw_metrics['recall_ai_generated']:.4f}` |",
        f"| **F1 (`ai_generated`)** | `{raw_metrics['f1_ai_generated']:.4f}` |",
        f"| **Precision (`real`)** | `{raw_metrics['precision_real']:.4f}` |",
        f"| **Recall (`real`)** | `{raw_metrics['recall_real']:.4f}` |",
        f"| **F1 (`real`)** | `{raw_metrics['f1_real']:.4f}` |",
        f"| **ROC-AUC** | `{raw_metrics['roc_auc']:.4f}` |",
        f"| **Confusion Matrix `[[TN, FP], [FN, TP]]`** | `{raw_metrics['confusion_matrix']}` |",
        "",
        "## Probability Calibration (Validation-Only Temperature Scaling)",
        "",
        f"- **Temperature `T`** (fitted strictly on validation logits): `{temp_T:.4f}`",
        f"- **Test ECE (10-bin)**: `{raw_ece:.4f}` → **`{cal_ece:.4f}`**",
        f"- **Test Brier Score**: `{raw_brier:.4f}` → **`{cal_brier:.4f}`**",
        f"- **Test NLL**: `{raw_nll:.4f}` → **`{cal_nll:.4f}`**",
        "",
        "## Visualizations",
        "- [`cifake_confusion_matrix.png`](cifake_confusion_matrix.png)",
        "- [`cifake_training_curves.png`](cifake_training_curves.png)",
        "- [`cifake_reliability_diagram.png`](cifake_reliability_diagram.png)",
        "",
        "## Critical Limitations",
        "",
    ] + [f"- {l}" for l in metrics_payload["limitations"]]
    REPORT_MD_OUT.write_text("\n".join(md), encoding="utf-8")

    print(f"\n[DONE] Saved model -> {MODEL_OUT}")
    print(f"[DONE] Saved metrics -> {METRICS_OUT}")
    print(f"[DONE] Saved report -> {REPORT_MD_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
