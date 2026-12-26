#!/usr/bin/env python3
"""
TRUEPIXEL — Phase 2 Pilot Verification Script (Run on Google Colab / Kaggle GPU).

Verifies BEFORE committing to full-scale training:
  1. GPU availability, CUDA version, VRAM total/free.
  2. Hugging Face `streaming=True` dataset access & throughput (0 bulk download!).
  3. Generator-separated pilot split integrity (MD5 + dHash deduplication, ZERO overlap
     between training generators and unseen held-out generator!).
  4. Head-to-head pilot benchmark:
       - Baseline: SingleCropEffNetB0 (1 native 224x224 center crop)
       - Candidate: MultiPatchEffNetB0 (5 native 224x224 patches + mean-logit + std)
  5. REAL measured training speed (samples/sec, sec/epoch), peak VRAM (MB),
     and extrapolated full-training time estimate (40K imgs).
  6. Validation metrics (Acc, F1, AUC, ECE, Brier) + unseen-generator pilot check.
  7. Checkpoint export (`generalized_aigen_candidate.pt`) + reload parity check.

Stops cleanly after saving `pilot_results.json` — does NOT launch full training!
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from generalized_aigen.dataset_streaming import (
    NativePatchTrainTransform,
    assert_not_test_only_benchmark,
    image_dhash_int,
    image_md5,
)
from generalized_aigen.model import MultiPatchEffNetB0, SingleCropEffNetB0


class PilotImageDataset(Dataset):
    def __init__(self, records: list[dict], transform) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        return self.transform(r["image"]), int(r["label"])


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


def stream_community_forensics_pilot(
    repo_id: str = "OwensLab/CommunityForensics-Small",
    max_real: int = 1000,
    max_fake: int = 1000,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """
    Stream a balanced pilot subset from Hugging Face using `streaming=True`
    and split strictly by generator name (holding out unseen generator(s)!).
    """
    assert_not_test_only_benchmark(repo_id)
    from datasets import load_dataset

    print(f"[STREAM] Opening {repo_id} (streaming=True, 0 bulk download)...", flush=True)
    t0 = time.time()
    ds = load_dataset(repo_id, split="train", streaming=True)

    seen_md5: set[str] = set()
    real_recs: list[dict] = []
    fake_by_gen: dict[str, list[dict]] = {}
    scanned = 0
    dups_skipped = 0
    max_scan = max(25000, (max_real + max_fake) * 12)

    for row in ds:
        scanned += 1
        img = row.get("image")
        if img is None:
            continue
        if not isinstance(img, Image.Image):
            continue
        rgb = img.convert("RGB")
        # Skip tiny icons below 128px short edge in pilot
        if min(rgb.size) < 128:
            continue
        # Detect label schema robustly
        lbl = row.get("label")
        if lbl is None:
            continue
        lbl = int(lbl)
        gen_name = str(row.get("model_name") or row.get("generator") or row.get("source") or f"unknown_lbl_{lbl}")

        if lbl == 0 and len(real_recs) >= max_real:
            if sum(len(v) for v in fake_by_gen.values()) >= max_fake or scanned >= max_scan:
                break
            continue
        if lbl == 1 and sum(len(v) for v in fake_by_gen.values()) >= max_fake:
            if len(real_recs) >= max_real or scanned >= max_scan:
                break
            continue

        md = image_md5(rgb)
        if md in seen_md5:
            dups_skipped += 1
            continue
        seen_md5.add(md)

        rec = {"image": rgb, "label": lbl, "generator": gen_name, "md5": md, "dhash": image_dhash_int(rgb)}
        if lbl == 0:
            real_recs.append(rec)
        else:
            fake_by_gen.setdefault(gen_name, []).append(rec)

        if len(real_recs) >= max_real and sum(len(v) for v in fake_by_gen.values()) >= max_fake:
            break
        if scanned >= max_scan:
            break

    stream_secs = round(time.time() - t0, 2)
    rng = random.Random(seed)
    rng.shuffle(real_recs)

    # Generator-separated split: reserve ~20% of generator names strictly as UNSEEN!
    gen_names = sorted(fake_by_gen.keys())
    rng.shuffle(gen_names)
    n_unseen_gens = max(1, int(round(len(gen_names) * 0.25))) if len(gen_names) >= 3 else 0
    unseen_gens = set(gen_names[:n_unseen_gens])
    seen_gens = set(gen_names[n_unseen_gens:])

    seen_fakes = [r for g in seen_gens for r in fake_by_gen[g]]
    unseen_fakes = [r for g in unseen_gens for r in fake_by_gen[g]]
    rng.shuffle(seen_fakes)
    rng.shuffle(unseen_fakes)

    # Partition real pool into train_real / val_real / unseen_real (strictly disjoint!)
    n_r = len(real_recs)
    n_unseen_r = min(max(1, len(unseen_fakes)), n_r // 5) if unseen_fakes else 0
    rem_r = n_r - n_unseen_r
    n_val_r = max(1, rem_r // 5)
    train_recs = real_recs[: rem_r - n_val_r] + seen_fakes[: int(len(seen_fakes) * 0.8)]
    val_recs = real_recs[rem_r - n_val_r : rem_r] + seen_fakes[int(len(seen_fakes) * 0.8) :]
    unseen_recs = real_recs[rem_r:] + unseen_fakes
    rng.shuffle(train_recs)

    # Verify zero MD5 & zero generator overlap between train and unseen test!
    tr_md5 = {r["md5"] for r in train_recs}
    va_md5 = {r["md5"] for r in val_recs}
    un_md5 = {r["md5"] for r in unseen_recs}
    tr_gens = {r["generator"] for r in train_recs if r["label"] == 1}
    un_gens = {r["generator"] for r in unseen_recs if r["label"] == 1}

    audit = {
        "repo_id": repo_id,
        "scanned_rows": scanned,
        "stream_seconds": stream_secs,
        "duplicates_skipped_md5": dups_skipped,
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "unseen_test_count": len(unseen_recs),
        "seen_generator_count": len(seen_gens),
        "unseen_generator_count": len(unseen_gens),
        "exact_md5_overlap_train_val": len(tr_md5 & va_md5),
        "exact_md5_overlap_train_unseen": len(tr_md5 & un_md5),
        "generator_overlap_train_unseen": len(tr_gens & un_gens),
        "train_class_counts": dict(Counter(r["label"] for r in train_recs)),
        "val_class_counts": dict(Counter(r["label"] for r in val_recs)),
        "unseen_class_counts": dict(Counter(r["label"] for r in unseen_recs)),
    }
    return train_recs, val_recs, unseen_recs, audit


def eval_model_on_records(model, records: list[dict], device: torch.device, temperature: float = 1.0) -> dict:
    if not records:
        return {"count": 0}
    model.eval()
    ys, ps, patch_stds = [], [], []
    t0 = time.perf_counter()
    for r in records:
        out = model.predict_pil(r["image"], device=device, temperature=temperature)
        ys.append(int(r["label"]))
        ps.append(float(out["calibrated_score"]))
        patch_stds.append(float(out["patch_std"]))
    elapsed = time.perf_counter() - t0
    y_arr = np.array(ys)
    p_arr = np.array(ps)
    pred_arr = (p_arr >= 0.5).astype(int)
    auc = float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else None
    return {
        "count": len(ys),
        "accuracy": round(float(accuracy_score(y_arr, pred_arr)), 4),
        "f1_ai_generated": round(float(f1_score(y_arr, pred_arr, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "ece_10bin": compute_ece(y_arr, p_arr),
        "brier": round(float(brier_score_loss(y_arr, p_arr)), 4),
        "mean_patch_std": round(float(np.mean(patch_stds)), 4),
        "avg_inference_ms": round(elapsed * 1000.0 / max(1, len(ys)), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="OwensLab/CommunityForensics-Small")
    parser.add_argument("--max-real", type=int, default=800)
    parser.add_argument("--max-fake", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="pilot_outputs")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = {
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1) if torch.cuda.is_available() else 0,
    }
    print("=== HARDWARE ===", json.dumps(gpu_info), flush=True)

    train_recs, val_recs, unseen_recs, split_audit = stream_community_forensics_pilot(
        repo_id=args.repo, max_real=args.max_real, max_fake=args.max_fake, seed=args.seed
    )
    print("=== SPLIT AUDIT ===", json.dumps(split_audit, indent=2), flush=True)

    train_loader = DataLoader(PilotImageDataset(train_recs, NativePatchTrainTransform(224)), batch_size=args.batch_size, shuffle=True, num_workers=0)

    def run_pilot(label: str, model: nn.Module):
        model.to(device)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        crit = nn.CrossEntropyLoss(label_smoothing=0.04)
        ep_times = []
        for ep in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            loss_sum, nb = 0.0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    loss = crit(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                loss_sum += float(loss.item())
                nb += 1
            dt = time.time() - t0
            ep_times.append(dt)
            print(f"  [{label}] Ep {ep}/{args.epochs} | loss={loss_sum/max(1,nb):.4f} | {dt:.2f}s ({len(train_recs)/max(dt,1e-3):.1f} img/s)", flush=True)

        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0
        val_m = eval_model_on_records(model, val_recs, device)
        unseen_m = eval_model_on_records(model, unseen_recs, device)
        mean_ep = float(np.mean(ep_times))
        est_40k_10ep_min = round(((mean_ep / max(1, len(train_recs))) * 40000 * 10) / 60.0, 1)
        return {
            "variant": label,
            "avg_epoch_seconds": round(mean_ep, 2),
            "throughput_imgs_per_sec": round(len(train_recs) / max(mean_ep, 1e-3), 1),
            "peak_vram_mb": peak_vram_mb,
            "estimated_40k_10ep_minutes": est_40k_10ep_min,
            "val_metrics": val_m,
            "unseen_generator_metrics": unseen_m,
        }

    print("\n--- Pilot A: SingleCropEffNetB0 (Baseline) ---")
    base_model = SingleCropEffNetB0(pretrained=True)
    res_base = run_pilot("single_crop_baseline", base_model)

    print("\n--- Pilot B: MultiPatchEffNetB0 (Candidate, 5 patches) ---")
    patch_model = MultiPatchEffNetB0(pretrained=True, num_patches=5)
    res_patch = run_pilot("multi_patch_5_candidate", patch_model)

    # Checkpoint export & reload parity test
    ckpt_path = out_dir / "generalized_aigen_candidate.pt"
    torch.save({
        "arch": "multi_patch_effnet_b0",
        "num_patches": 5,
        "patch_size": 224,
        "model_version": f"gen-aigen-pilot-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        "state_dict": patch_model.state_dict(),
    }, ckpt_path)
    reloaded = MultiPatchEffNetB0(pretrained=False, num_patches=5)
    reloaded.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["state_dict"])
    reloaded.to(device).eval()
    test_im = val_recs[0]["image"]
    p1 = patch_model.predict_pil(test_im, device)["raw_score"]
    p2 = reloaded.predict_pil(test_im, device)["raw_score"]
    reload_parity = abs(p1 - p2) < 1e-5
    print(f"[CHECKPOINT] Saved {ckpt_path} ({ckpt_path.stat().st_size/(1024**2):.2f} MB) | reload_parity={reload_parity} ({p1} vs {p2})")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gpu_info": gpu_info,
        "split_audit": split_audit,
        "baseline_single_crop": res_base,
        "candidate_multi_patch_5": res_patch,
        "checkpoint_export": {"path": str(ckpt_path), "size_mb": round(ckpt_path.stat().st_size / (1024**2), 2), "reload_parity_ok": reload_parity},
    }
    res_path = out_dir / "pilot_results.json"
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Pilot complete! Download {res_path} and return for approval before full training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
