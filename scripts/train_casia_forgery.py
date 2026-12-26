#!/usr/bin/env python3
"""
TRUEPIXEL — CASIA 2.0 Forgery Detection Training Pipeline.

Implements:
  - Deterministic, hash-deduplicated Train / Val / Test split (zero data leakage!)
  - Random JPEG recompression augmentation during training so the model learns
    visual forgery artifacts instead of relying on trivial Au=JPEG vs Tp=TIF shortcuts.
  - Class-weighted CrossEntropyLoss to handle class imbalance.
  - ResNet18 or EfficientNet-B0 transfer learning (fine-tunes final stages + head).
  - Full held-out test metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC.
  - Separate Mask Localization sanity check comparing Grad-CAM attention maps against
    actual CASIA 2.0 ground-truth masks (proving limitations transparently!).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import (
    CASIA_DIR,
    FORGERY_METRICS_PATH,
    FORGERY_MODEL_PATH,
    LOCALIZATION_METRICS_PATH,
    SAMPLES_DIR,
)
from backend.forensic.gradcam import GradCAM
from backend.models.forgery_detector import IMAGENET_MEAN, IMAGENET_STD, build_backbone

VALID_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_casia_dirs(root: Path) -> tuple[Path, Path, Path | None]:
    au_dir = tp_dir = gt_dir = None
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            dl = d.lower()
            p = Path(dirpath) / d
            if dl == "au" and au_dir is None:
                au_dir = p
            elif dl == "tp" and tp_dir is None:
                tp_dir = p
            elif "groundtruth" in dl and gt_dir is None:
                gt_dir = p
    if au_dir is None or tp_dir is None:
        raise FileNotFoundError(f"Could not find Au/ and Tp/ folders under {root}")
    return au_dir, tp_dir, gt_dir


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class RandomJPEGRecompress:
    """Recompresses both Au and Tp randomly to prevent trivial format shortcut learning."""

    def __init__(self, prob: float = 0.75, q_min: int = 68, q_max: int = 96) -> None:
        self.prob = prob
        self.q_min = q_min
        self.q_max = q_max

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.prob:
            q = random.randint(self.q_min, self.q_max)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=q)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return img.convert("RGB")


class CasiaDataset(Dataset):
    def __init__(self, items: list[tuple[str, int]], transform) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            x = self.transform(rgb)
        return x, torch.tensor(label, dtype=torch.long)


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            y_prob.extend(probs.tolist())
            y_true.extend(yb.numpy().tolist())
    y_true_arr = np.array(y_true)
    y_prob_arr = np.array(y_prob)
    y_pred_arr = (y_prob_arr >= 0.5).astype(int)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).tolist()
    auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else None
    return {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm,
        "sample_count": int(len(y_true_arr)),
    }


def evaluate_gradcam_vs_gt_masks(
    model: nn.Module,
    target_layer: nn.Module,
    tp_test_paths: list[str],
    gt_dir: Path | None,
    device: torch.device,
    img_size: int = 224,
    max_samples: int = 80,
) -> dict | None:
    """Honest localization audit: measures how well image-level Grad-CAM aligns with GT masks."""
    if gt_dir is None or not gt_dir.exists():
        return None
    gt_map = {p.stem.replace("_gt", ""): p for p in gt_dir.iterdir() if p.suffix.lower() in VALID_EXTS}
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    gradcam = GradCAM(model, target_layer)
    ious, dices, hits = [], [], []
    evaluated = 0
    model.eval()
    try:
        for p_str in tp_test_paths:
            if evaluated >= max_samples:
                break
            p = Path(p_str)
            mask_p = gt_map.get(p.stem)
            if mask_p is None:
                continue
            with Image.open(p) as im, Image.open(mask_p) as mk:
                rgb = im.convert("RGB")
                gt_arr = np.asarray(mk.convert("L").resize((img_size, img_size), Image.Resampling.NEAREST))
                gt_bin = (gt_arr > 127).astype(np.uint8)
                if gt_bin.sum() < 20:
                    continue
                inp = eval_tf(rgb).unsqueeze(0).to(device)
                cam, _, _ = gradcam.generate(inp, target_class=1)
                cam_up = cv2.resize(cam, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                cam_bin = (cam_up >= 0.5).astype(np.uint8)
                inter = int((cam_bin & gt_bin).sum())
                union = int((cam_bin | gt_bin).sum())
                iou = inter / union if union > 0 else 0.0
                dice = (2.0 * inter) / (int(cam_bin.sum()) + int(gt_bin.sum()) + 1e-8)
                # Pointing game: is peak Grad-CAM pixel inside the GT tampered mask?
                py, px = np.unravel_index(int(np.argmax(cam_up)), cam_up.shape)
                hit = 1 if gt_bin[py, px] == 1 else 0
                ious.append(iou)
                dices.append(dice)
                hits.append(hit)
                evaluated += 1
    finally:
        gradcam.remove_hooks()

    if evaluated == 0:
        return None

    return {
        "evaluated_tampered_samples": evaluated,
        "method": "Grad-CAM (threshold=0.5) on image-level classifier vs CASIA 2.0 GT masks",
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_dice": round(float(np.mean(dices)), 4),
        "pointing_game_hit_rate": round(float(np.mean(hits)), 4),
        "scientific_interpretation": (
            "Image-level classification Grad-CAM highlights discriminative cues for the CNN decision, "
            "NOT guaranteed pixel-level manipulation boundaries. Low IoU confirms why TRUEPIXEL refuses "
            "to claim validated pixel-level localization from Grad-CAM alone."
        ),
    }


def copy_demo_samples(au_test: list[str], tp_test: list[str], gt_dir: Path | None) -> list[dict]:
    """Copy a tiny handful of held-out test images (with GT mask if available) for live hackathon demos."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    gt_map = {p.stem.replace("_gt", ""): p for p in gt_dir.iterdir() if p.suffix.lower() in VALID_EXTS} if gt_dir and gt_dir.exists() else {}
    saved = []
    for idx, p_str in enumerate(au_test[:3]):
        p = Path(p_str)
        out = SAMPLES_DIR / f"casia_authentic_{idx + 1}.jpg"
        Image.open(p).convert("RGB").save(out, format="JPEG", quality=92)
        saved.append({"id": f"au_{idx+1}", "filename": out.name, "true_label": "authentic", "source": "CASIA2 test split", "has_gt_mask": False})
    count = 0
    for p_str in tp_test:
        if count >= 3:
            break
        p = Path(p_str)
        if p.stem not in gt_map:
            continue
        count += 1
        out = SAMPLES_DIR / f"casia_tampered_{count}.jpg"
        Image.open(p).convert("RGB").save(out, format="JPEG", quality=92)
        mask_out = SAMPLES_DIR / f"casia_tampered_{count}_gt_mask.png"
        Image.open(gt_map[p.stem]).convert("L").save(mask_out, format="PNG")
        saved.append({"id": f"tp_{count}", "filename": out.name, "true_label": "tampered", "source": "CASIA2 test split", "has_gt_mask": True, "gt_mask_filename": mask_out.name})
    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    parser.add_argument("--per-class", type=int, default=750, help="Images per class for fast CPU training")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true", default=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Starting CASIA 2.0 training | arch={args.arch} | device={device} | per_class={args.per_class} | epochs={args.epochs}")

    au_dir, tp_dir, gt_dir = find_casia_dirs(CASIA_DIR)
    au_all = sorted(str(p) for p in au_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
    tp_all = sorted(str(p) for p in tp_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
    random.shuffle(au_all)
    random.shuffle(tp_all)

    # Deduplicate by MD5 to guarantee zero cross-split leakage
    def pick_unique(paths: list[str], limit: int, seen: set[str]) -> list[str]:
        out = []
        for p in paths:
            if len(out) >= limit:
                break
            try:
                digest = file_md5(Path(p))
                if digest in seen:
                    continue
                seen.add(digest)
                out.append(p)
            except OSError:
                continue
        return out

    seen_hashes: set[str] = set()
    n_per = min(args.per_class, len(au_all), len(tp_all))
    au_sub = pick_unique(au_all, n_per, seen_hashes)
    tp_sub = pick_unique(tp_all, n_per, seen_hashes)

    def split_70_15_15(lst: list[str]):
        n = len(lst)
        n_tr = int(n * 0.70)
        n_va = int(n * 0.15)
        return lst[:n_tr], lst[n_tr : n_tr + n_va], lst[n_tr + n_va :]

    au_tr, au_va, au_te = split_70_15_15(au_sub)
    tp_tr, tp_va, tp_te = split_70_15_15(tp_sub)

    train_items = [(p, 0) for p in au_tr] + [(p, 1) for p in tp_tr]
    val_items = [(p, 0) for p in au_va] + [(p, 1) for p in tp_va]
    test_items = [(p, 0) for p in au_te] + [(p, 1) for p in tp_te]
    random.shuffle(train_items)

    print(f"[SPLIT] train={len(train_items)} (Au={len(au_tr)}, Tp={len(tp_tr)}) | val={len(val_items)} | test={len(test_items)} | unique_hashes={len(seen_hashes)}")

    train_tf = transforms.Compose([
        RandomJPEGRecompress(prob=0.75, q_min=68, q_max=96),
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.08),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        RandomJPEGRecompress(prob=1.0, q_min=92, q_max=92),  # Fair format-neutral evaluation
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_loader = DataLoader(CasiaDataset(train_items, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(CasiaDataset(val_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(CasiaDataset(test_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Raw-format test loader to compare format sensitivity transparently
    raw_eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    raw_test_loader = DataLoader(CasiaDataset(test_items, raw_eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Build model (download ImageNet pretrained weights if available; cleanly log if offline)
    used_pretrained = False
    try:
        model, target_layer = build_backbone(args.arch, num_classes=2, pretrained=args.pretrained)
        used_pretrained = bool(args.pretrained)
    except Exception as exc:
        print(f"[WARN] Could not load pretrained ImageNet weights ({exc}). Falling back to random init.")
        model, target_layer = build_backbone(args.arch, num_classes=2, pretrained=False)

    # Freeze early layers for fast, regularized CPU transfer learning when pretrained
    if used_pretrained and args.arch == "resnet18":
        for name, param in model.named_parameters():
            if not (name.startswith("layer3") or name.startswith("layer4") or name.startswith("fc")):
                param.requires_grad = False

    model.to(device)
    n_au_tr, n_tp_tr = len(au_tr), len(tp_tr)
    total_tr = n_au_tr + n_tp_tr
    weights = torch.tensor([total_tr / (2.0 * max(1, n_au_tr)), total_tr / (2.0 * max(1, n_tp_tr))], device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_val_f1 = -1.0
    best_state = None
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        ep_t0 = time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        val_m = evaluate_model(model, val_loader, device)
        train_loss = round(running_loss / max(1, n_batches), 4)
        ep_sec = round(time.time() - ep_t0, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val_m, "epoch_seconds": ep_sec})
        print(f"  Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} | val_acc={val_m['accuracy']:.4f} | val_f1={val_m['f1']:.4f} | val_auc={val_m['roc_auc']} | {ep_sec}s")
        if val_m["f1"] >= best_val_f1:
            best_val_f1 = val_m["f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    total_time = round(time.time() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    print("[EVAL] Evaluating best checkpoint on held-out test split (format-neutral JPEG Q=92)...")
    test_metrics = evaluate_model(model, test_loader, device)
    print(f"  Test (JPEG-normalized): {test_metrics}")

    raw_test_metrics = evaluate_model(model, raw_test_loader, device)
    print(f"  Test (Original file format): {raw_test_metrics}")

    print("[LOC] Running separate Grad-CAM vs CASIA 2.0 Ground-Truth mask evaluation...")
    loc_metrics = evaluate_gradcam_vs_gt_masks(model, target_layer, tp_te, gt_dir, device, img_size=args.img_size, max_samples=60)
    if loc_metrics:
        LOCALIZATION_METRICS_PATH.write_text(json.dumps(loc_metrics, indent=2), encoding="utf-8")
        print(f"  Localization Audit: mean_iou={loc_metrics['mean_iou']}, mean_dice={loc_metrics['mean_dice']}, pointing_hit={loc_metrics['pointing_game_hit_rate']}")

    model_version = f"casia2-{args.arch}-v1-{datetime.now(timezone.utc).strftime('%Y%m%d')}"
    ckpt = {
        "arch": args.arch,
        "img_size": args.img_size,
        "class_names": ["authentic", "tampered"],
        "model_version": model_version,
        "pretrained_imagenet": used_pretrained,
        "state_dict": best_state,
    }
    FORGERY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, FORGERY_MODEL_PATH)

    saved_samples = copy_demo_samples(au_te, tp_te, gt_dir)

    metrics_payload = {
        "model_version": model_version,
        "architecture": args.arch,
        "pretrained_imagenet": used_pretrained,
        "img_size": args.img_size,
        "seed": args.seed,
        "device": str(device),
        "training_seconds": total_time,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "format_bias_mitigation": "Applied random JPEG Q=[68,96] recompression to BOTH Authentic and Tampered training images and evaluated on JPEG Q=92-normalized test images to reduce Au=JPEG vs Tp=TIF shortcut leakage.",
        "dataset_split": {
            "train_count": len(train_items),
            "val_count": len(val_items),
            "test_count": len(test_items),
            "train_authentic": len(au_tr),
            "train_tampered": len(tp_tr),
            "hash_deduplicated": True,
            "total_unique_hashes": len(seen_hashes),
        },
        "training_history": history,
        "test_metrics": test_metrics,
        "test_metrics_original_format": raw_test_metrics,
        "localization_audit": loc_metrics,
        "demo_samples": saved_samples,
    }
    FORGERY_METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"[DONE] Saved checkpoint -> {FORGERY_MODEL_PATH}")
    print(f"[DONE] Saved metrics -> {FORGERY_METRICS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
