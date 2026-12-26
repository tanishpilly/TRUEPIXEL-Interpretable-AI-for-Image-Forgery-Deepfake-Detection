#!/usr/bin/env python3
"""
TRUEPIXEL — Standalone Head-to-Head Evaluation:
  1. Existing CIFAKE CifakeResNet32 (cifake-resnet32-v1-20261226)
  2. Candidate Pretrained OwensLab/commfor-model-384 (CVPR 2025, MIT, ViT-S/16 @ 384)

Strictly standalone! Does NOT modify any existing TRUEPIXEL checkpoints,
inference logic, Evidence Fusion, thresholds, or frontend files.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import CIFAKE_DIR, REPORTS_DIR
from backend.models.ai_generated_detector import AIGeneratedDetector


class CommForViT384(nn.Module):
    """Exact replica of OwensLab/Community-Forensics models.py ViTClassifier (small, 384, p16)."""

    def __init__(self) -> None:
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False)
        self.vit.head = nn.Linear(in_features=384, out_features=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x)


def load_commfor_local() -> CommForViT384:
    model_path = ROOT / "candidate_models" / "commfor-model-384" / "model.safetensors"
    model = CommForViT384()
    sd = load_file(str(model_path))
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return round(float(ece), 4)


def metrics_dict(ys: list[int], ps: list[float], times_ms: list[float]) -> dict:
    ya = np.array(ys)
    pa = np.array(ps)
    pred = (pa >= 0.5).astype(int)
    auc = float(roc_auc_score(ya, pa)) if len(np.unique(ya)) > 1 else None
    return {
        "n": len(ys),
        "accuracy": round(float(accuracy_score(ya, pred)), 4),
        "precision": round(float(precision_score(ya, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(ya, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(ya, pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "ece_10bin": compute_ece(ya, pa),
        "brier": round(float(brier_score_loss(ya, pa)), 4),
        "avg_inference_ms_cpu": round(float(np.mean(times_ms)), 1),
    }


def main() -> int:
    print("[LOAD] Loading existing CIFAKE detector + candidate OwensLab/commfor-model-384 (strict=True)...")
    cifake = AIGeneratedDetector()
    commfor = load_commfor_local()

    # Exact Community Forensics test transform (Resize short edge -> CenterCrop 384 -> ImageNet norm)
    cf_tf = transforms.Compose([
        transforms.Resize(384, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(384),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def run_commfor(img: Image.Image) -> tuple[float, float]:
        t0 = time.perf_counter()
        x = cf_tf(img.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            logit = commfor(x)[0, 0]
            p_fake = float(torch.sigmoid(logit).item())
        return p_fake, (time.perf_counter() - t0) * 1000.0

    def run_cifake(img: Image.Image) -> tuple[float, float]:
        t0 = time.perf_counter()
        r = cifake.predict(img)
        return float(r["score"]), (time.perf_counter() - t0) * 1000.0

    # --- 1. Qualitative Showcase: 6 Demo Samples + 4 Real User Uploads ---
    showcase = [
        ("A_casia_auth (384x256, real photo)", ROOT / "runtime/demo_samples/A_casia_authentic.jpg", 0),
        ("B_casia_splice (800x521, edited real)", ROOT / "runtime/demo_samples/B_casia_splicing.png", 0),
        ("C_casia_copymove (800x521, edited real)", ROOT / "runtime/demo_samples/C_casia_copymove.png", 0),
        ("D_cifake_real (32x32, real CIFAR-10)", ROOT / "runtime/demo_samples/D_cifake_real.jpg", 0),
        ("E_cifake_fake (32x32, SD v1.4 AI)", ROOT / "runtime/demo_samples/E_cifake_fake.jpg", 1),
        ("F_casia_ambig (637x387, edited real)", ROOT / "runtime/demo_samples/F_casia_ambiguous.jpg", 0),
        ("USER_WhatsApp_2.32 (728x1600)", ROOT / "runtime/uploads/TPX-756800B871/original.jpeg", None),
        ("USER_WhatsApp_2.29 (900x1600)", ROOT / "runtime/uploads/TPX-6A9C009067/original.jpeg", None),
        ("USER_test1.png (1197x1314)", ROOT / "runtime/uploads/TPX-06CAD41323/original.png", None),
        ("USER_dbms_poster (1024x1536)", ROOT / "runtime/uploads/TPX-9D97F54E62/original.jpeg", None),
    ]
    print("\n=== SIDE-BY-SIDE COMPARISON: DEMO SAMPLES & REAL USER UPLOADS ===")
    print(f"{'Image':40s} | {'CIFAKE P(AI)':>12s} | {'CommFor-384 P(AI)':>17s} | {'Notes'}")
    print("-" * 92)
    showcase_rows = []
    for name, fp, true_ai in showcase:
        im = ImageOps.exif_transpose(Image.open(fp)).convert("RGB")
        p_cif, ms_cif = run_cifake(im)
        p_cf, ms_cf = run_commfor(im)
        note = f"true={'AI' if true_ai==1 else ('real_photo' if true_ai==0 else 'user_unlabeled')}"
        print(f"{name:40s} | {p_cif:11.3f}  | {p_cf:16.3f}  | {note}")
        showcase_rows.append({
            "name": name, "size": list(im.size), "true_ai_label": true_ai,
            "cifake_p_ai": round(p_cif, 4), "cifake_ms": round(ms_cif, 1),
            "commfor384_p_ai": round(p_cf, 4), "commfor384_ms": round(ms_cf, 1),
        })

    # --- 2. Quantitative Suite A: Official CIFAKE Test Subset (n=60: 30 REAL / 30 FAKE, 32x32) ---
    cfk_real = sorted((CIFAKE_DIR / "test" / "REAL").iterdir())[:30]
    cfk_fake = sorted((CIFAKE_DIR / "test" / "FAKE").iterdir())[:30]
    ys_c, pcif_c, pcf_c, tcif_c, tcf_c = [], [], [], [], []
    for p, y in [(x, 0) for x in cfk_real] + [(x, 1) for x in cfk_fake]:
        im = Image.open(p).convert("RGB")
        a, ta = run_cifake(im)
        b, tb = run_commfor(im)
        ys_c.append(y); pcif_c.append(a); pcf_c.append(b); tcif_c.append(ta); tcf_c.append(tb)

    # --- 3. Quantitative Suite B: Unseen Authentic High-Res Photographs (CASIA V2 grouped test Au, n=30) ---
    split = json.loads((REPORTS_DIR / "casia_grouped_split.json").read_text(encoding="utf-8"))
    au_paths = [x["path"] for x in split["splits"]["test"] if x["label"] == 0][:30]
    fp_cif_au, fp_cf_au, tcif_a, tcf_a = [], [], [], []
    for ps in au_paths:
        im = Image.open(ps).convert("RGB")
        a, ta = run_cifake(im)
        b, tb = run_commfor(im)
        fp_cif_au.append(a); fp_cf_au.append(b); tcif_a.append(ta); tcf_a.append(tb)

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            "cifake": {"version": cifake.version, "arch": "CifakeResNet32 (32x32)", "domain": "CIFAR-10 vs SD v1.4 (32x32)"},
            "commfor_384": {"repo": "OwensLab/commfor-model-384", "arch": "ViT-S/16 @ 384 (CVPR 2025)", "license": "MIT", "domain": "Multi-generator (thousands of GANs/diffusion, high-res)"},
        },
        "showcase": showcase_rows,
        "suite_A_cifake_32x32_n60": {
            "cifake": metrics_dict(ys_c, pcif_c, tcif_c),
            "commfor_384": metrics_dict(ys_c, pcf_c, tcf_c),
        },
        "suite_B_casia_authentic_highres_n30_real_only": {
            "note": "All 30 are real natural photographs from untouched CASIA V2 grouped test set (false-positive rate test!).",
            "cifake_fpr_at_05": round(float(np.mean(np.array(fp_cif_au) >= 0.5)), 4),
            "cifake_mean_p_ai": round(float(np.mean(fp_cif_au)), 4),
            "cifake_avg_ms": round(float(np.mean(tcif_a)), 1),
            "commfor_384_fpr_at_05": round(float(np.mean(np.array(fp_cf_au) >= 0.5)), 4),
            "commfor_384_mean_p_ai": round(float(np.mean(fp_cf_au)), 4),
            "commfor_384_avg_ms": round(float(np.mean(tcf_a)), 1),
        },
    }
    print("\n=== QUANTITATIVE RESULTS ===")
    print(json.dumps({"suite_A_cifake_32x32_n60": results["suite_A_cifake_32x32_n60"], "suite_B_casia_real_only_n30": results["suite_B_casia_authentic_highres_n30_real_only"]}, indent=2))

    out = REPORTS_DIR / "pretrained_vs_cifake_eval.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
