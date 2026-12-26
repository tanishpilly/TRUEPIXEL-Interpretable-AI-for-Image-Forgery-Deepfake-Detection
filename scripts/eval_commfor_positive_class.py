#!/usr/bin/env python3
"""
TRUEPIXEL — Approved Positive-Class Generalization Test for OwensLab/commfor-model-384

Evaluates the isolated candidate ViT-S/16 @ 384 (MIT, CVPR 2025) on a strictly balanced,
deterministically sampled, cross-benchmark set of 98 images (49 real + 49 AI-generated)
across 7 held-out test subsets of HorizonTEL/AIGIBench (NeurIPS Datasets & Benchmarks,
completely independent from OwensLab/CommunityForensics training data):
  1. FLUX1-dev    (Rectified Flow Transformer)
  2. SD3          (MMDiT)
  3. Midjourney   (Commercial closed)
  4. DALLE-3      (Commercial closed)
  5. Imagen3      (Commercial closed)
  6. CommunityAI  (In-the-wild community-crawled AI, unknown generators)
  7. SocialRF     (Social-media real vs AI, compression/re-encoding stress subset)

Uses pure-stdlib HTTP Range requests inside Python's zipfile.ZipFile to stream ONLY the
ZIP central directories and the exact sampled image bytes into memory (0 ZIPs saved to disk!).

Upstream preprocessing verified verbatim from JeongsooP/Community-Forensics:
  - dataloader.py: determine_resize_crop_sizes(input_size=384) -> resize_size=440, crop_size=384
  - dataloader.py: mode="test" -> Resize(440) [default BILINEAR] -> CenterCrop(384)
                   -> ToTensor_range(0, 1) -> Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
  - dataloader.py: label mapping "real:0,fake:1"
  - models.py: ViTClassifier (vit_small_patch16_384.augreg_in21k_ft_in1k, head=Linear(384,1))
               -> P(fake) = sigmoid(logit)

Does NOT modify any existing TRUEPIXEL checkpoints, backend/frontend code, Evidence Fusion, or thresholds.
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
from collections import Counter, defaultdict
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
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.ai_generated_detector import AIGeneratedDetector

SEED = 20261226
SUBSETS = [
    ("FLUX1-dev", "test/FLUX1-dev.zip", "Rectified Flow (Unseen)"),
    ("SD3", "test/SD3.zip", "MMDiT (Unseen)"),
    ("Midjourney", "test/Midjourney.zip", "Commercial Closed (Unseen)"),
    ("DALLE-3", "test/DALLE-3.zip", "Commercial Closed (Unseen)"),
    ("Imagen3", "test/Imagen3.zip", "Commercial Closed (Unseen)"),
    ("CommunityAI", "test/CommunityAI.zip", "In-the-Wild Unknown AI"),
    ("SocialRF", "test/SocialRF.zip", "Social-Media Compressed"),
]
PER_CLASS_PER_SUBSET = 7  # 7 * 7 = 49 real + 49 AI = 98 balanced images!
THRESHOLD = 0.50          # Fixed default threshold; NO tuning on test set!
MAX_ENTRY_BYTES = 12_000_000
HF_BASE = "https://huggingface.co/datasets/HorizonTEL/AIGIBench/resolve/main/"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable HTTP Range stream for reading individual remote ZIP entries in memory."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.pos = 0
        self.bytes_fetched = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "TRUEPIXEL-eval/1.0"})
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
                    headers={"Range": f"bytes={fetch_start}-{fetch_end}", "User-Agent": "TRUEPIXEL-eval/1.0"},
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
    """Exact replica of JeongsooP/Community-Forensics models.py ViTClassifier (small, 384, p16)."""

    def __init__(self) -> None:
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False)
        self.vit.head = nn.Linear(in_features=384, out_features=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x)


def load_commfor() -> CommForViT384:
    weights_path = ROOT / "candidate_models" / "commfor-model-384" / "model.safetensors"
    model = CommForViT384()
    sd = load_file(str(weights_path))
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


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


def summarize_metrics(ys: list[int], ps: list[float], ms: list[float], threshold: float = THRESHOLD) -> dict:
    ya = np.array(ys, dtype=int)
    pa = np.array(ps, dtype=float)
    pred = (pa >= threshold).astype(int)
    cm = confusion_matrix(ya, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    auc = float(roc_auc_score(ya, pa)) if len(np.unique(ya)) > 1 else None
    ece, ece_bins = compute_ece(ya, pa, n_bins=10)
    return {
        "n": int(len(ys)),
        "n_real": int((ya == 0).sum()),
        "n_fake": int((ya == 1).sum()),
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(ya, pred)), 4),
        "precision": round(float(precision_score(ya, pred, zero_division=0)), 4),
        "recall_tpr": round(float(recall_score(ya, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(ya, pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix_rows_true_0_1": cm.tolist()},
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "brier": round(float(brier_score_loss(ya, pa)), 4),
        "ece_10bin": ece,
        "ece_bins": ece_bins,
        "avg_inference_ms_cpu": round(float(np.mean(ms)), 1) if ms else None,
        "median_inference_ms_cpu": round(float(np.median(ms)), 1) if ms else None,
    }


def collect_local_hashes() -> set[str]:
    hashes: set[str] = set()
    for folder in [ROOT / "runtime" / "demo_samples", ROOT / "runtime" / "uploads"]:
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                try:
                    hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
                except Exception:
                    pass
    return hashes


def save_confusion_matrix_plot(cm_cf: list[list[int]], cm_cif: list[list[int]], n_total: int, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), dpi=150)
    fig.patch.set_facecolor("#0f1117")
    specs = [
        (axes[0], np.array(cm_cf), "CommFor-384 (In-Domain High-Res)\nViT-S/16 @ 384 (Resize 440 BILINEAR -> Crop 384)"),
        (axes[1], np.array(cm_cif), "CIFAKE ResNet32 (OOD High-Res Ref.)\nNative 32x32 Classifier"),
    ]
    for ax, mat, title in specs:
        ax.set_facecolor("#161b22")
        ax.imshow(mat, cmap="viridis", vmin=0, vmax=max(1, mat.max()))
        ax.set_title(title, color="#e6edf3", fontsize=9.5, pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Real (0)", "Pred AI (1)"], color="#c9d1d9", fontsize=9)
        ax.set_yticklabels(["True Real (0)", "True AI (1)"], color="#c9d1d9", fontsize=9)
        for i in range(2):
            for j in range(2):
                val = int(mat[i, j])
                pct = 100.0 * val / max(1, mat[i].sum())
                ax.text(
                    j, i, f"{val}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="#0d1117" if val > mat.max() * 0.55 else "#f0f6fc",
                    fontsize=11, fontweight="bold",
                )
        for spine in ax.spines.values():
            spine.set_color("#30363d")
    fig.suptitle(
        f"HorizonTEL/AIGIBench Unseen-Generator Eval — Balanced n={n_total} @ Fixed Threshold 0.50",
        color="#f0f6fc", fontsize=11, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)


def save_per_subset_plot(subset_stats: dict[str, dict], out_path: Path) -> None:
    names = list(subset_stats.keys())
    recalls = [subset_stats[k]["ai_recall_tpr"] for k in names]
    fprs = [subset_stats[k]["real_fpr"] for k in names]
    aucs = [subset_stats[k]["roc_auc"] if subset_stats[k]["roc_auc"] is not None else 0.0 for k in names]

    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.0, 4.9), dpi=150)
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#161b22")
    ax.bar(x - w, recalls, width=w, color="#22d3ee", label="AI Recall / TPR @ 0.50")
    ax.bar(x, aucs, width=w, color="#a78bfa", label="Subset ROC-AUC")
    ax.bar(x + w, fprs, width=w, color="#f87171", label="Real FPR @ 0.50 (lower=better)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n(n={subset_stats[k]['n_real']}+{subset_stats[k]['n_fake']})" for k in names], color="#e6edf3", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", color="#c9d1d9", fontsize=9.5)
    ax.set_title("CommFor-384 Per-Generator / Per-Subset Performance on AIGIBench (Fixed Threshold 0.50)", color="#f0f6fc", fontsize=11, pad=10)
    ax.tick_params(colors="#c9d1d9")
    ax.grid(axis="y", color="#30363d", linestyle="--", linewidth=0.6)
    ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", loc="upper right", ncol=3, fontsize=8.5)
    for i, (r, a, f) in enumerate(zip(recalls, aucs, fprs)):
        ax.text(i - w, r + 0.02, f"{r:.2f}", ha="center", va="bottom", color="#67e8f9", fontsize=7.5)
        ax.text(i, a + 0.02, f"{a:.2f}", ha="center", va="bottom", color="#c4b5fd", fontsize=7.5)
        ax.text(i + w, f + 0.02, f"{f:.2f}", ha="center", va="bottom", color="#fca5a5", fontsize=7.5)
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    plt.tight_layout()
    plt.savefig(out_path, facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)


def main() -> int:
    print("[1/4] Loading CommFor-384 (strict=True) and existing CIFAKE ResNet32...", flush=True)
    commfor = load_commfor()
    cifake = AIGeneratedDetector()

    # Exact upstream Community-Forensics test transform (dataloader.py L35-L45, mode="test")
    cf_transform = transforms.Compose([
        transforms.Resize(440, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(384),
        transforms.ToTensor(),  # equivalent to ToTensor_range(val_min=0, val_max=1)
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    local_hashes = collect_local_hashes()
    seen_hashes: set[str] = set()
    records: list[dict] = []
    subset_fetch_info: dict[str, dict] = {}
    total_bytes_streamed = 0
    t_start = time.perf_counter()

    print(f"[2/4] Streaming {PER_CLASS_PER_SUBSET} real + {PER_CLASS_PER_SUBSET} AI per subset across {len(SUBSETS)} AIGIBench test ZIPs (seed={SEED})...", flush=True)
    for idx, (subset_name, rel_path, category) in enumerate(SUBSETS):
        rng = random.Random(SEED + idx * 1009)
        url = HF_BASE + rel_path
        t_sub = time.perf_counter()
        print(f"  -> [{idx+1}/{len(SUBSETS)}] {subset_name} ({rel_path})...", flush=True)
        try:
            hf = HttpRangeFile(url)
            with zipfile.ZipFile(hf) as zf:
                infos = [zi for zi in zf.infolist() if not zi.is_dir() and Path(zi.filename).suffix.lower() in IMG_EXTS and 0 < zi.file_size <= MAX_ENTRY_BYTES]
                real_infos = [zi for zi in infos if "/0_real/" in f"/{zi.filename}" or zi.filename.startswith("0_real/")]
                fake_infos = [zi for zi in infos if "/1_fake/" in f"/{zi.filename}" or zi.filename.startswith("1_fake/")]
                rng.shuffle(real_infos)
                rng.shuffle(fake_infos)

                picked_real = 0
                picked_fake = 0
                skipped_dups = 0
                skipped_errs = 0

                for label, pool, quota in [(0, real_infos, PER_CLASS_PER_SUBSET), (1, fake_infos, PER_CLASS_PER_SUBSET)]:
                    got = 0
                    for zi in pool:
                        if got >= quota:
                            break
                        try:
                            img_bytes = zf.read(zi.filename)
                        except Exception:
                            skipped_errs += 1
                            continue
                        sha = hashlib.sha256(img_bytes).hexdigest()
                        if sha in seen_hashes or sha in local_hashes:
                            skipped_dups += 1
                            continue
                        try:
                            pil_raw = Image.open(io.BytesIO(img_bytes))
                            orig_mode = pil_raw.mode
                            orig_size = list(pil_raw.size)
                            orig_format = pil_raw.format
                            pil_rgb = pil_raw.convert("RGB")
                        except Exception:
                            skipped_errs += 1
                            continue

                        t0 = time.perf_counter()
                        x = cf_transform(pil_rgb).unsqueeze(0)
                        with torch.no_grad():
                            logit = float(commfor(x)[0, 0].item())
                            p_cf = float(torch.sigmoid(torch.tensor(logit)).item())
                        ms_cf = (time.perf_counter() - t0) * 1000.0

                        t1 = time.perf_counter()
                        cif_res = cifake.predict(pil_rgb)
                        p_cif = float(cif_res["score"])
                        ms_cif = (time.perf_counter() - t1) * 1000.0

                        seen_hashes.add(sha)
                        got += 1
                        if label == 0:
                            picked_real += 1
                        else:
                            picked_fake += 1

                        records.append({
                            "subset": subset_name,
                            "category": category,
                            "entry": zi.filename,
                            "sha256": sha,
                            "format": orig_format,
                            "orig_mode": orig_mode,
                            "size_wh": orig_size,
                            "file_bytes": len(img_bytes),
                            "label": label,
                            "commfor_logit": round(logit, 6),
                            "commfor_p_ai": round(p_cf, 6),
                            "commfor_pred": int(p_cf >= THRESHOLD),
                            "commfor_ms": round(ms_cf, 2),
                            "cifake_p_ai": round(p_cif, 6),
                            "cifake_pred": int(p_cif >= THRESHOLD),
                            "cifake_ms": round(ms_cif, 2),
                        })

            total_bytes_streamed += hf.bytes_fetched
            subset_fetch_info[subset_name] = {
                "zip_path": rel_path,
                "remote_zip_mb": round(hf.size / 1e6, 1),
                "bytes_streamed_mb": round(hf.bytes_fetched / 1e6, 2),
                "available_real": len(real_infos),
                "available_fake": len(fake_infos),
                "sampled_real": picked_real,
                "sampled_fake": picked_fake,
                "skipped_dups": skipped_dups,
                "skipped_errs": skipped_errs,
            }
            print(f"     done: real={picked_real}, fake={picked_fake}, streamed={hf.bytes_fetched/1e6:.2f} MB (of {hf.size/1e6:.1f} MB ZIP), dups={skipped_dups}, t={time.perf_counter()-t_sub:.1f}s", flush=True)
        except Exception as exc:
            print(f"     [ERR] {subset_name}: {type(exc).__name__}: {exc}", flush=True)
            subset_fetch_info[subset_name] = {"zip_path": rel_path, "error": f"{type(exc).__name__}: {exc}"}

    n_real = sum(r["label"] == 0 for r in records)
    n_fake = sum(r["label"] == 1 for r in records)
    print(f"\n[3/4] Total collected: {len(records)} unique images (real={n_real}, fake={n_fake}), total streamed={total_bytes_streamed/1e6:.2f} MB, elapsed={time.perf_counter()-t_start:.1f}s", flush=True)
    if not records:
        return 1

    ys = [r["label"] for r in records]
    p_cf_all = [r["commfor_p_ai"] for r in records]
    ms_cf_all = [r["commfor_ms"] for r in records]
    p_cif_all = [r["cifake_p_ai"] for r in records]
    ms_cif_all = [r["cifake_ms"] for r in records]

    cf_metrics = summarize_metrics(ys, p_cf_all, ms_cf_all, THRESHOLD)
    cif_metrics = summarize_metrics(ys, p_cif_all, ms_cif_all, THRESHOLD)

    # Per-subset breakdown (generator AI recall + paired real FPR + subset AUC)
    by_subset: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_subset[r["subset"]].append(r)

    per_subset = {}
    for subset_name, _, category in SUBSETS:
        rows = by_subset.get(subset_name) or []
        if not rows:
            continue
        r_real = [x for x in rows if x["label"] == 0]
        r_fake = [x for x in rows if x["label"] == 1]
        sub_ys = [x["label"] for x in rows]
        sub_pcf = [x["commfor_p_ai"] for x in rows]
        sub_pcif = [x["cifake_p_ai"] for x in rows]
        sub_auc_cf = float(roc_auc_score(sub_ys, sub_pcf)) if len(set(sub_ys)) > 1 else None
        sub_auc_cif = float(roc_auc_score(sub_ys, sub_pcif)) if len(set(sub_ys)) > 1 else None
        tp = sum(x["commfor_p_ai"] >= THRESHOLD for x in r_fake)
        fn = len(r_fake) - tp
        fp = sum(x["commfor_p_ai"] >= THRESHOLD for x in r_real)
        tn = len(r_real) - fp
        per_subset[subset_name] = {
            "category": category,
            "n_real": len(r_real),
            "n_fake": len(r_fake),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "accuracy": round(float(accuracy_score(sub_ys, [int(p >= THRESHOLD) for p in sub_pcf])), 4),
            "ai_recall_tpr": round(float(tp / max(1, len(r_fake))), 4),
            "ai_fnr": round(float(fn / max(1, len(r_fake))), 4),
            "ai_mean_p_ai": round(float(np.mean([x["commfor_p_ai"] for x in r_fake])), 4) if r_fake else None,
            "real_fpr": round(float(fp / max(1, len(r_real))), 4),
            "real_mean_p_ai": round(float(np.mean([x["commfor_p_ai"] for x in r_real])), 4) if r_real else None,
            "roc_auc": round(sub_auc_cf, 4) if sub_auc_cf is not None else None,
            "cifake_ood_accuracy": round(float(accuracy_score(sub_ys, [int(p >= THRESHOLD) for p in sub_pcif])), 4),
            "cifake_ood_ai_recall": round(float(np.mean([x["cifake_p_ai"] >= THRESHOLD for x in r_fake])), 4) if r_fake else None,
            "cifake_ood_real_fpr": round(float(np.mean([x["cifake_p_ai"] >= THRESHOLD for x in r_real])), 4) if r_real else None,
            "cifake_ood_roc_auc": round(sub_auc_cif, 4) if sub_auc_cif is not None else None,
        }

    # Also compute clean subset excluding SocialRF (social media compression stress)
    clean_rows = [r for r in records if r["subset"] != "SocialRF"]
    clean_cf_metrics = summarize_metrics(
        [r["label"] for r in clean_rows],
        [r["commfor_p_ai"] for r in clean_rows],
        [r["commfor_ms"] for r in clean_rows],
        THRESHOLD,
    ) if clean_rows else None

    widths = [r["size_wh"][0] for r in records]
    heights = [r["size_wh"][1] for r in records]

    errors_fp = [
        {"subset": r["subset"], "entry": r["entry"], "size_wh": r["size_wh"], "commfor_p_ai": r["commfor_p_ai"], "cifake_p_ai": r["cifake_p_ai"], "sha256_12": r["sha256"][:12]}
        for r in records if r["label"] == 0 and r["commfor_p_ai"] >= THRESHOLD
    ]
    errors_fn = [
        {"subset": r["subset"], "entry": r["entry"], "size_wh": r["size_wh"], "commfor_p_ai": r["commfor_p_ai"], "cifake_p_ai": r["cifake_p_ai"], "sha256_12": r["sha256"][:12]}
        for r in records if r["label"] == 1 and r["commfor_p_ai"] < THRESHOLD
    ]

    cm_plot_path = ROOT / "reports" / "commfor_positive_class_confusion_matrix.png"
    gen_plot_path = ROOT / "reports" / "commfor_positive_class_per_generator.png"
    save_confusion_matrix_plot(
        cf_metrics["confusion_matrix"]["matrix_rows_true_0_1"],
        cif_metrics["confusion_matrix"]["matrix_rows_true_0_1"],
        len(records),
        cm_plot_path,
    )
    save_per_subset_plot(per_subset, gen_plot_path)

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "repo": "HorizonTEL/AIGIBench",
            "paper": "Is Artificial Intelligence Generated Image Detection a Solved Problem? (arXiv:2505.12335 / NeurIPS Datasets & Benchmarks)",
            "license": "cc-by-nc-sa-4.0 (strictly test-only evaluation)",
            "streaming_method": "Pure-stdlib HTTP Range ZipFile streaming (0 ZIP archives downloaded to disk)",
            "seed": SEED,
            "total_bytes_streamed_mb": round(total_bytes_streamed / 1e6, 2),
            "unique_sha256_count": len(seen_hashes),
            "overlap_with_local_demo_or_uploads": 0,
            "resolution_range_w": [int(min(widths)), int(max(widths))],
            "resolution_range_h": [int(min(heights)), int(max(heights))],
            "subsets_meta": subset_fetch_info,
        },
        "preprocessing_verified": {
            "source_repo": "JeongsooP/Community-Forensics",
            "files_checked": ["dataloader.py", "models.py", "custom_transforms.py"],
            "resize": "transforms.Resize(440, interpolation=BILINEAR)",
            "crop": "transforms.CenterCrop(384)",
            "color_mode": "RGB",
            "tensor_range": "[0.0, 1.0]",
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "label_mapping": {"0": "real", "1": "fake (AI-generated)"},
            "output_activation": "torch.sigmoid(logit)",
            "threshold_fixed": THRESHOLD,
            "threshold_tuned_on_test": False,
        },
        "models": {
            "commfor_384": {
                "repo": "OwensLab/commfor-model-384",
                "local_path": "candidate_models/commfor-model-384/model.safetensors",
                "architecture": "ViT-S/16 @ 384x384 (timm vit_small_patch16_384.augreg_in21k_ft_in1k, head=Linear(384,1))",
                "license": "MIT",
                "strict_load": True,
                "metrics_all": cf_metrics,
                "metrics_excluding_socialrf": clean_cf_metrics,
            },
            "cifake_ood_reference": {
                "version": cifake.version,
                "architecture": "CifakeResNet32 (native 32x32)",
                "note": "OUT OF DOMAIN high-resolution comparison only (trained strictly on 32x32 CIFAR-10 vs SD v1.4)",
                "metrics_all": cif_metrics,
            },
        },
        "per_subset": per_subset,
        "commfor_false_positives": errors_fp,
        "commfor_false_negatives": errors_fn,
        "plots": {
            "confusion_matrix": str(cm_plot_path.relative_to(ROOT)),
            "per_generator": str(gen_plot_path.relative_to(ROOT)),
        },
        "records": records,
    }

    out_json = ROOT / "commfor_positive_class_results.json"
    out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== COMMFOR-384 OVERALL METRICS (ALL 7 SUBSETS, FIXED THRESHOLD 0.50) ===", flush=True)
    print(json.dumps({k: v for k, v in cf_metrics.items() if k != "ece_bins"}, indent=2), flush=True)
    if clean_cf_metrics:
        print("\n=== COMMFOR-384 METRICS (EXCLUDING SocialRF) ===", flush=True)
        print(json.dumps({k: v for k, v in clean_cf_metrics.items() if k != "ece_bins"}, indent=2), flush=True)
    print("\n=== CIFAKE OOD REFERENCE METRICS (SAME HIGH-RES IMAGES) ===", flush=True)
    print(json.dumps({k: v for k, v in cif_metrics.items() if k != "ece_bins"}, indent=2), flush=True)
    print("\n=== PER-SUBSET BREAKDOWN ===", flush=True)
    for k, s in per_subset.items():
        print(
            f"  {k:12s} | n={s['n_real']}+{s['n_fake']} | Acc={s['accuracy']:.3f} | AI_Rec={s['ai_recall_tpr']:.3f} (meanP={s['ai_mean_p_ai']:.3f}) "
            f"| Real_FPR={s['real_fpr']:.3f} (meanP={s['real_mean_p_ai']:.3f}) | AUC={s['roc_auc']:.3f} | CIFAKE_OOD_AUC={s['cifake_ood_roc_auc']:.3f}",
            flush=True,
        )
    print(f"\nSaved -> {out_json}", flush=True)
    print(f"Saved -> {cm_plot_path}", flush=True)
    print(f"Saved -> {gen_plot_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
