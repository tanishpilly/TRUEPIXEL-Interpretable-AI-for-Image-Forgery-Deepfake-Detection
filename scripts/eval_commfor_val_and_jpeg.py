#!/usr/bin/env python3
"""
TRUEPIXEL — Disjoint Validation, JPEG Robustness & Validation-Only Calibration for CommFor-384

1. Strictly excludes all 98 SHA-256 hashes AND entry names from commfor_positive_class_results.json
   (plus any files in runtime/demo_samples/ and runtime/uploads/).
2. Streams a balanced 98-image disjoint validation set (49 real + 49 AI, 7+7 per subset) from
   HorizonTEL/AIGIBench using pure-stdlib HTTP Range ZipFile reads (0 ZIPs saved to disk).
3. Evaluates CommFor-384 (exact upstream Resize 440 BILINEAR -> CenterCrop 384 -> ImageNet norm)
   at: (a) original quality, (b) JPEG Q85, (c) JPEG Q65.
4. Fits validation-only calibration WITHOUT touching the 98-image test set:
   - Pure Temperature Scaling: sigmoid(logit / T)
   - Platt / Logistic Scaling: sigmoid(a * logit + b)
   Evaluates BOTH via Leave-One-Subset-Out (LOSO) cross-validation inside the validation set!
5. Keeps candidate completely isolated; does NOT modify trained_models/, backend/, frontend/,
   Evidence Fusion, thresholds, or commfor_positive_class_results.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file
from scipy.optimize import minimize, minimize_scalar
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
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
TEST_JSON = ROOT / "commfor_positive_class_results.json"

VAL_SEED = 9001077  # Completely different seed from test (20261226)
SUBSETS = [
    ("FLUX1-dev", "test/FLUX1-dev.zip"),
    ("SD3", "test/SD3.zip"),
    ("Midjourney", "test/Midjourney.zip"),
    ("DALLE-3", "test/DALLE-3.zip"),
    ("Imagen3", "test/Imagen3.zip"),
    ("CommunityAI", "test/CommunityAI.zip"),
    ("SocialRF", "test/SocialRF.zip"),
]
PER_CLASS_PER_SUBSET = 7  # 49 real + 49 AI = 98 disjoint validation images
THRESHOLD = 0.50
MAX_ENTRY_BYTES = 12_000_000
HF_BASE = "https://huggingface.co/datasets/HorizonTEL/AIGIBench/resolve/main/"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
QUALITIES = ["original", "jpeg_q85", "jpeg_q65"]


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url = url
        self.pos = 0
        self.bytes_fetched = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "TRUEPIXEL-val/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            self.size = int(r.headers["Content-Length"])
            self.url = r.geturl()
        self._cache_start = 0
        self._cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size - 1, self.pos + n - 1)
        if self._cache_start <= self.pos and end < self._cache_start + len(self._cache):
            off = self.pos - self._cache_start
            data = self._cache[off : off + n]
            self.pos += len(data)
            return data
        fetch_start = self.pos
        fetch_end = min(self.size - 1, max(end, fetch_start + 524288 - 1)) if n <= 524288 else end
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={"Range": f"bytes={fetch_start}-{fetch_end}", "User-Agent": "TRUEPIXEL-val/1.0"},
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    buf = r.read()
                self.bytes_fetched += len(buf)
                self._cache_start = fetch_start
                self._cache = buf
                data = buf[: end - fetch_start + 1]
                self.pos += len(data)
                return data
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.8 * (attempt + 1))
        return b""


class CommForViT384(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False)
        self.vit.head = nn.Linear(in_features=384, out_features=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x)


def load_commfor() -> CommForViT384:
    weights_path = ROOT / "candidate_models" / "commfor-model-384" / "model.safetensors"
    model = CommForViT384()
    model.load_state_dict(load_file(str(weights_path)), strict=True)
    model.eval()
    return model


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    bins = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"range": [round(lo, 1), round(hi, 1)], "count": 0, "mean_prob": None, "empirical_acc": None})
            continue
        mp = float(y_prob[mask].mean())
        ea = float(y_true[mask].mean())
        ece += (cnt / n) * abs(ea - mp)
        bins.append({"range": [round(lo, 1), round(hi, 1)], "count": cnt, "mean_prob": round(mp, 4), "empirical_acc": round(ea, 4)})
    return round(float(ece), 4), bins


def summarize_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = THRESHOLD) -> dict:
    pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    p_clip = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    nll = float(log_loss(y_true, p_clip, labels=[0, 1]))
    ece, ece_bins = compute_ece(y_true, y_prob, n_bins=10)
    return {
        "n": int(len(y_true)),
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall_tpr": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "rows_true_0_1": cm.tolist()},
        "fpr": round(float(fp / max(1, fp + tn)), 4),
        "fnr": round(float(fn / max(1, fn + tp)), 4),
        "nll": round(nll, 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece_10bin": ece,
        "ece_bins": ece_bins,
    }


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(T: float) -> float:
        p = np.clip(sigmoid_np(logits / T), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.15, 10.0), method="bounded")
    return float(res.x)


def fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    # Slight L2 regularization (lambda=1e-3) prevents exploding weights on small validation slices
    def obj(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        if a <= 0.05:
            return 1e6
        p = np.clip(sigmoid_np(a * logits + b), 1e-7, 1.0 - 1e-7)
        ce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        reg = 1e-3 * ((a - 1.0) ** 2 + b ** 2)
        return float(ce + reg)

    res = minimize(obj, x0=np.array([1.0, 0.0]), method="Nelder-Mead", options={"maxiter": 2000})
    a, b = float(res.x[0]), float(res.x[1])
    return max(0.05, a), b


def load_exclusions() -> tuple[set[str], set[str]]:
    """Read ONLY hashes and entry names (never test logits/labels!) to enforce strict disjointness."""
    excluded_hashes: set[str] = set()
    excluded_entries: set[str] = set()
    if TEST_JSON.exists():
        data = json.loads(TEST_JSON.read_text(encoding="utf-8"))
        for r in data.get("records") or []:
            if r.get("sha256"):
                excluded_hashes.add(r["sha256"])
            if r.get("entry"):
                excluded_entries.add(r["entry"])
    for folder in [ROOT / "runtime" / "demo_samples", ROOT / "runtime" / "uploads"]:
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                try:
                    excluded_hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
                except Exception:
                    pass
    return excluded_hashes, excluded_entries


def save_plots(per_subset_q: dict[str, dict[str, dict]], cal_curves: dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=150)
    fig.patch.set_facecolor("#0f1117")

    # Left panel: Per-subset AI Recall across original / JPEG Q85 / JPEG Q65
    ax = axes[0]
    ax.set_facecolor("#161b22")
    names = list(per_subset_q.keys())
    x = np.arange(len(names))
    w = 0.25
    colors = {"original": "#22d3ee", "jpeg_q85": "#a78bfa", "jpeg_q65": "#fb923c"}
    labels = {"original": "Original", "jpeg_q85": "JPEG Q85", "jpeg_q65": "JPEG Q65"}
    for i, q in enumerate(QUALITIES):
        vals = [per_subset_q[s][q]["ai_recall_tpr"] for s in names]
        ax.bar(x + (i - 1) * w, vals, width=w, color=colors[q], label=labels[q])
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", color="#e6edf3", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, color="#e6edf3", fontsize=8.5, rotation=15)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("AI Recall / TPR @ 0.50", color="#c9d1d9", fontsize=9)
    ax.set_title("JPEG Robustness: AI Recall per Generator (n=7 AI each)", color="#f0f6fc", fontsize=10, pad=10)
    ax.grid(axis="y", color="#30363d", linestyle="--", linewidth=0.6)
    ax.tick_params(colors="#c9d1d9")
    ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)
    for sp in ax.spines.values():
        sp.set_color("#30363d")

    # Right panel: Reliability diagram (raw vs LOSO Temp vs LOSO Platt on original quality)
    ax2 = axes[1]
    ax2.set_facecolor("#161b22")
    ax2.plot([0, 1], [0, 1], "--", color="#6e7681", linewidth=1.2, label="Perfect calibration")
    styles = [
        ("raw", "#f87171", "o-", "Raw sigmoid"),
        ("loso_temp", "#22d3ee", "s-", "LOSO Temp scaling"),
        ("loso_platt", "#34d399", "^-", "LOSO Platt (a·z+b)"),
    ]
    for key, col, fmt, lbl in styles:
        bins = cal_curves[key]["ece_bins"]
        xs = [b["mean_prob"] for b in bins if b["count"] > 0]
        ys = [b["empirical_acc"] for b in bins if b["count"] > 0]
        ece = cal_curves[key]["ece_10bin"]
        ax2.plot(xs, ys, fmt, color=col, linewidth=1.8, markersize=5.5, label=f"{lbl} (ECE={ece:.3f})")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("Mean predicted P(AI)", color="#c9d1d9", fontsize=9)
    ax2.set_ylabel("Empirical AI frequency", color="#c9d1d9", fontsize=9)
    ax2.set_title("Validation-Only Reliability Diagram (Original, LOSO CV)", color="#f0f6fc", fontsize=10, pad=10)
    ax2.grid(color="#30363d", linestyle="--", linewidth=0.6)
    ax2.tick_params(colors="#c9d1d9")
    ax2.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8, loc="upper left")
    for sp in ax2.spines.values():
        sp.set_color("#30363d")

    fig.suptitle("CommFor-384 Disjoint Validation (n=98: 49 Real / 49 AI) — JPEG Robustness & Calibration", color="#f0f6fc", fontsize=11, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)


def main() -> int:
    t_all = time.perf_counter()
    excluded_hashes, excluded_entries = load_exclusions()
    print(f"[1/4] Loaded {len(excluded_hashes)} excluded SHA-256 hashes & {len(excluded_entries)} excluded test entries.", flush=True)
    if len(excluded_hashes) < 98:
        print("[WARN] Expected at least 98 excluded test hashes!", flush=True)

    commfor = load_commfor()
    cf_tf = transforms.Compose([
        transforms.Resize(440, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(384),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def infer_logit(img: Image.Image) -> tuple[float, float, float]:
        t0 = time.perf_counter()
        x = cf_tf(img).unsqueeze(0)
        with torch.no_grad():
            logit = float(commfor(x)[0, 0].item())
        p = float(sigmoid_np(np.array([logit]))[0])
        return logit, p, (time.perf_counter() - t0) * 1000.0

    seen_hashes: set[str] = set()
    records: list[dict] = []
    stream_meta: dict[str, dict] = {}
    total_streamed_mb = 0.0

    print(f"[2/4] Streaming disjoint validation set ({PER_CLASS_PER_SUBSET} real + {PER_CLASS_PER_SUBSET} AI x {len(SUBSETS)} subsets, seed={VAL_SEED})...", flush=True)
    for idx, (subset_name, rel_path) in enumerate(SUBSETS):
        rng = random.Random(VAL_SEED + idx * 1013)
        t_sub = time.perf_counter()
        print(f"  -> [{idx+1}/{len(SUBSETS)}] {subset_name}...", flush=True)
        try:
            hf = HttpRangeFile(HF_BASE + rel_path)
            with zipfile.ZipFile(hf) as zf:
                infos = [
                    zi for zi in zf.infolist()
                    if not zi.is_dir()
                    and Path(zi.filename).suffix.lower() in IMG_EXTS
                    and 0 < zi.file_size <= MAX_ENTRY_BYTES
                    and zi.filename not in excluded_entries
                ]
                real_infos = [zi for zi in infos if "/0_real/" in f"/{zi.filename}" or zi.filename.startswith("0_real/")]
                fake_infos = [zi for zi in infos if "/1_fake/" in f"/{zi.filename}" or zi.filename.startswith("1_fake/")]
                rng.shuffle(real_infos)
                rng.shuffle(fake_infos)

                picked = {0: 0, 1: 0}
                skipped_excl = 0
                skipped_err = 0

                for label, pool in [(0, real_infos), (1, fake_infos)]:
                    for zi in pool:
                        if picked[label] >= PER_CLASS_PER_SUBSET:
                            break
                        try:
                            raw = zf.read(zi.filename)
                        except Exception:
                            skipped_err += 1
                            continue
                        sha = hashlib.sha256(raw).hexdigest()
                        if sha in excluded_hashes or sha in seen_hashes:
                            skipped_excl += 1
                            continue
                        try:
                            pil_raw = Image.open(io.BytesIO(raw))
                            fmt = pil_raw.format
                            size_wh = list(pil_raw.size)
                            img_orig = pil_raw.convert("RGB")
                        except Exception:
                            skipped_err += 1
                            continue

                        img_q85 = jpeg_roundtrip(img_orig, 85)
                        img_q65 = jpeg_roundtrip(img_orig, 65)

                        z0, p0, ms0 = infer_logit(img_orig)
                        z85, p85, ms85 = infer_logit(img_q85)
                        z65, p65, ms65 = infer_logit(img_q65)

                        seen_hashes.add(sha)
                        picked[label] += 1
                        records.append({
                            "subset": subset_name,
                            "entry": zi.filename,
                            "sha256": sha,
                            "format": fmt,
                            "size_wh": size_wh,
                            "label": label,
                            "original": {"logit": round(z0, 6), "p_ai": round(p0, 6), "pred": int(p0 >= THRESHOLD), "ms": round(ms0, 1)},
                            "jpeg_q85": {"logit": round(z85, 6), "p_ai": round(p85, 6), "pred": int(p85 >= THRESHOLD), "ms": round(ms85, 1)},
                            "jpeg_q65": {"logit": round(z65, 6), "p_ai": round(p65, 6), "pred": int(p65 >= THRESHOLD), "ms": round(ms65, 1)},
                        })

            mb = round(hf.bytes_fetched / 1e6, 2)
            total_streamed_mb += mb
            stream_meta[subset_name] = {"streamed_mb": mb, "real": picked[0], "fake": picked[1], "skipped_excl_or_dup": skipped_excl, "skipped_err": skipped_err}
            print(f"     done: real={picked[0]}, fake={picked[1]}, streamed={mb} MB, excl={skipped_excl}, t={time.perf_counter()-t_sub:.1f}s", flush=True)
        except Exception as exc:
            print(f"     [ERR] {subset_name}: {type(exc).__name__}: {exc}", flush=True)
            stream_meta[subset_name] = {"error": f"{type(exc).__name__}: {exc}"}

    # Verify strict zero overlap with test set
    overlap = len(seen_hashes & excluded_hashes)
    print(f"\n[3/4] Collected {len(records)} unique validation images (overlap with test={overlap}), streamed={total_streamed_mb:.2f} MB.", flush=True)
    if overlap != 0 or len(records) == 0:
        raise RuntimeError(f"Disjointness check failed: overlap={overlap}, n={len(records)}")

    y = np.array([r["label"] for r in records], dtype=int)
    subset_arr = np.array([r["subset"] for r in records])

    # Metrics by quality condition (raw sigmoid @ fixed 0.50)
    by_quality = {}
    per_subset_q: dict[str, dict[str, dict]] = defaultdict(dict)
    for q in QUALITIES:
        logits = np.array([r[q]["logit"] for r in records], dtype=float)
        probs = np.array([r[q]["p_ai"] for r in records], dtype=float)
        ms = [r[q]["ms"] for r in records]
        m = summarize_metrics(y, probs, THRESHOLD)
        m["avg_ms_cpu"] = round(float(np.mean(ms)), 1)
        m["median_ms_cpu"] = round(float(np.median(ms)), 1)
        by_quality[q] = m

        for s, _ in SUBSETS:
            mask = subset_arr == s
            if mask.sum() == 0:
                continue
            ys = y[mask]
            ps = probs[mask]
            r_mask = ys == 0
            f_mask = ys == 1
            auc = float(roc_auc_score(ys, ps)) if len(np.unique(ys)) > 1 else None
            pred = (ps >= THRESHOLD).astype(int)
            cm = confusion_matrix(ys, pred, labels=[0, 1])
            per_subset_q[s][q] = {
                "n_real": int(r_mask.sum()),
                "n_fake": int(f_mask.sum()),
                "accuracy": round(float(accuracy_score(ys, pred)), 4),
                "ai_recall_tpr": round(float(pred[f_mask].mean()), 4),
                "ai_mean_p_ai": round(float(ps[f_mask].mean()), 4),
                "real_fpr": round(float(pred[r_mask].mean()), 4),
                "real_mean_p_ai": round(float(ps[r_mask].mean()), 4),
                "roc_auc": round(auc, 4) if auc is not None else None,
                "confusion_matrix_rows_0_1": cm.tolist(),
            }

    # --- 4. Validation-Only Calibration (Original Quality + Applied to JPEG Q85/Q65 + LOSO CV) ---
    z_orig = np.array([r["original"]["logit"] for r in records], dtype=float)
    p_orig_raw = sigmoid_np(z_orig)

    # Full validation fit (saved for potential future use; NOT applied to live app)
    T_val = fit_temperature(z_orig, y)
    a_val, b_val = fit_platt(z_orig, y)

    # Leave-One-Subset-Out (LOSO) CV inside validation set to avoid optimistic in-sample calibration!
    loso_temp_probs = np.zeros_like(z_orig)
    loso_platt_probs = np.zeros_like(z_orig)
    loso_params = {}
    unique_subsets = [s for s, _ in SUBSETS if (subset_arr == s).any()]
    for hold in unique_subsets:
        tr = subset_arr != hold
        te = subset_arr == hold
        T_h = fit_temperature(z_orig[tr], y[tr])
        a_h, b_h = fit_platt(z_orig[tr], y[tr])
        loso_temp_probs[te] = sigmoid_np(z_orig[te] / T_h)
        loso_platt_probs[te] = sigmoid_np(a_h * z_orig[te] + b_h)
        loso_params[hold] = {"T": round(T_h, 4), "platt_a": round(a_h, 4), "platt_b": round(b_h, 4)}

    calibration_summary = {
        "fitted_on": "Disjoint AIGIBench validation set ONLY (original quality, n=98); test set untouched",
        "temp_scaling": {"T": round(T_val, 4)},
        "platt_scaling": {"a": round(a_val, 4), "b": round(b_val, 4), "implied_logit_05_cutoff": round(-b_val / a_val, 4), "implied_raw_p_at_cal_05": round(float(sigmoid_np(np.array([-b_val / a_val]))[0]), 4)},
        "original_quality": {
            "raw": summarize_metrics(y, p_orig_raw, THRESHOLD),
            "in_sample_temp": summarize_metrics(y, sigmoid_np(z_orig / T_val), THRESHOLD),
            "in_sample_platt": summarize_metrics(y, sigmoid_np(a_val * z_orig + b_val), THRESHOLD),
            "loso_temp": summarize_metrics(y, loso_temp_probs, THRESHOLD),
            "loso_platt": summarize_metrics(y, loso_platt_probs, THRESHOLD),
        },
        "applied_to_jpeg": {},
        "loso_fold_params": loso_params,
    }
    for q in ["jpeg_q85", "jpeg_q65"]:
        zq = np.array([r[q]["logit"] for r in records], dtype=float)
        calibration_summary["applied_to_jpeg"][q] = {
            "raw": summarize_metrics(y, sigmoid_np(zq), THRESHOLD),
            "temp_from_orig": summarize_metrics(y, sigmoid_np(zq / T_val), THRESHOLD),
            "platt_from_orig": summarize_metrics(y, sigmoid_np(a_val * zq + b_val), THRESHOLD),
        }

    # Check PNG vs JPEG shift on original quality
    fmt_counts = {
        "real_jpeg": int(sum(r["label"] == 0 and r["format"] == "JPEG" for r in records)),
        "real_png": int(sum(r["label"] == 0 and r["format"] == "PNG" for r in records)),
        "ai_jpeg": int(sum(r["label"] == 1 and r["format"] == "JPEG" for r in records)),
        "ai_png": int(sum(r["label"] == 1 and r["format"] == "PNG" for r in records)),
    }

    # Save isolated plot, isolated calibration JSON, and root results JSON
    plot_path = ROOT / "reports" / "commfor_val_jpeg_robustness.png"
    save_plots(
        per_subset_q,
        {
            "raw": calibration_summary["original_quality"]["raw"],
            "loso_temp": calibration_summary["original_quality"]["loso_temp"],
            "loso_platt": calibration_summary["original_quality"]["loso_platt"],
        },
        plot_path,
    )

    cal_out = ROOT / "candidate_models" / "commfor-model-384" / "commfor_val_calibration.json"
    cal_out.write_text(json.dumps({
        "model_repo": "OwensLab/commfor-model-384",
        "fitted_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "HorizonTEL/AIGIBench disjoint validation split (seed=9001077, n=98, 0 overlap with 98-image test)",
        "temperature_scaling": {"T": round(T_val, 4)},
        "platt_scaling": {"a": round(a_val, 4), "b": round(b_val, 4)},
        "status": "ISOLATED CANDIDATE CALIBRATION — NOT WIRED INTO LIVE APP",
    }, indent=2), encoding="utf-8")

    out_json = ROOT / "commfor_val_jpeg_results.json"
    out_json.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t_all, 1),
        "disjointness_verified": {
            "excluded_test_sha256_count": len(excluded_hashes),
            "val_unique_sha256_count": len(seen_hashes),
            "overlap_with_test_set": overlap,
            "val_seed": VAL_SEED,
        },
        "streaming_summary": {"total_streamed_mb": round(total_streamed_mb, 2), "subsets": stream_meta},
        "original_format_counts": fmt_counts,
        "by_quality_raw": by_quality,
        "per_subset_by_quality": dict(per_subset_q),
        "validation_only_calibration": calibration_summary,
        "plot": str(plot_path.relative_to(ROOT)),
        "calibration_file": str(cal_out.relative_to(ROOT)),
        "records": records,
    }, indent=2), encoding="utf-8")

    print("\n=== [4/4] ROBUSTNESS SUMMARY (RAW SIGMOID @ FIXED 0.50) ===", flush=True)
    for q in QUALITIES:
        m = by_quality[q]
        print(f"  {q:8s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall_tpr']:.4f} | F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f} | FPR={m['fpr']:.4f} | FNR={m['fnr']:.4f} | ECE={m['ece_10bin']:.4f} | Brier={m['brier']:.4f} | NLL={m['nll']:.4f} | CM={m['confusion_matrix']['rows_true_0_1']}", flush=True)

    print("\n=== VALIDATION-ONLY CALIBRATION (ORIGINAL QUALITY, LOSO CV) ===", flush=True)
    print(f"  Full-val fit: Temp T={T_val:.4f} | Platt a={a_val:.4f}, b={b_val:.4f} (raw p@cal=0.5: {calibration_summary['platt_scaling']['implied_raw_p_at_cal_05']:.4f})", flush=True)
    for k, m in calibration_summary["original_quality"].items():
        print(f"  {k:16s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall_tpr']:.4f} | F1={m['f1']:.4f} | FPR={m['fpr']:.4f} | ECE={m['ece_10bin']:.4f} | Brier={m['brier']:.4f} | NLL={m['nll']:.4f}", flush=True)

    print("\n=== PER-SUBSET AI RECALL (ORIG -> Q85 -> Q65) & REAL FPR ===", flush=True)
    for s, _ in SUBSETS:
        if s not in per_subset_q:
            continue
        o, q85, q65 = per_subset_q[s]["original"], per_subset_q[s]["jpeg_q85"], per_subset_q[s]["jpeg_q65"]
        print(f"  {s:12s} | AI Rec: {o['ai_recall_tpr']:.2f} -> {q85['ai_recall_tpr']:.2f} -> {q65['ai_recall_tpr']:.2f} | Real FPR: {o['real_fpr']:.2f} -> {q85['real_fpr']:.2f} -> {q65['real_fpr']:.2f} | AUC: {o['roc_auc']:.3f} -> {q85['roc_auc']:.3f} -> {q65['roc_auc']:.3f}", flush=True)

    print(f"\nSaved -> {out_json}", flush=True)
    print(f"Saved -> {cal_out}", flush=True)
    print(f"Saved -> {plot_path}", flush=True)
    print(f"Total elapsed: {time.perf_counter()-t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
