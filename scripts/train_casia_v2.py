#!/usr/bin/env python3
"""
TRUEPIXEL — CASIA 2.0 Forgery Detector V2: Leak-Free Grouped-Split Training &
Architecture Comparison (ResNet18 vs EfficientNet-B0).

Key scientific guarantees:
  - Uses the IDENTICAL source-photo grouped split (reports/casia_grouped_split.json)
    for both architectures.
  - Zero test-set peeking: checkpoint selection, early stopping, architecture selection,
    AND temperature scaling calibration ALL use VALIDATION data strictly.
  - Preserves V1 checkpoints, calibration files, and audit reports completely untouched.
  - Evaluates Authentic, Tampered, Splicing (Tp_D), and Copy-Move (Tp_S) metrics separately
    on the untouched grouped test set (both JPEG-normalized Q=92 and original format).
"""

from __future__ import annotations

import argparse
import io
import json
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

from backend.config import REPORTS_DIR, TRAINED_MODELS_DIR
from backend.models.forgery_detector import IMAGENET_MEAN, IMAGENET_STD, build_backbone

SPLIT_JSON = REPORTS_DIR / "casia_grouped_split.json"


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ForensicJPEGAug:
    """Random JPEG recompression applied identically to Au and Tp to reduce format bias."""

    def __init__(self, prob: float = 0.65, q_min: int = 72, q_max: int = 96) -> None:
        self.prob = prob
        self.q_min = q_min
        self.q_max = q_max

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = img.convert("RGB")
        if random.random() < self.prob:
            q = random.randint(self.q_min, self.q_max)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return rgb


class GroupedCasiaDataset(Dataset):
    def __init__(self, items: list[dict], transform) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        with Image.open(it["path"]) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(it["label"]), it["subtype"]


def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    logits_l, y_l, sub_l = [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, yb, sb in loader:
            lg = model(xb.to(device)).cpu().numpy()
            logits_l.append(lg)
            y_l.append(yb.numpy())
            sub_l.extend(list(sb))
    elapsed = time.perf_counter() - t0
    logits = np.concatenate(logits_l, axis=0)
    ys = np.concatenate(y_l, axis=0)
    avg_ms = (elapsed * 1000.0) / max(1, len(ys))
    return logits, ys, sub_l, round(avg_ms, 2)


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


def eval_detailed(y_true: np.ndarray, y_prob: np.ndarray, subtypes: list[str], thresh: float = 0.5) -> dict:
    y_pred = (y_prob >= thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Subtype metrics: Splicing (Tp_D vs Au), Copy-Move (Tp_S vs Au)
    def subtype_recall(sub_key: str) -> dict:
        idxs = [i for i, s in enumerate(subtypes) if s == sub_key]
        if not idxs:
            return {"count": 0, "recall": None, "f1_vs_au": None}
        au_idxs = [i for i, y in enumerate(y_true) if y == 0]
        rec = float((y_pred[idxs] == 1).mean())
        # F1 considering authentic + this tampered subtype
        comb = au_idxs + idxs
        f1_sub = float(f1_score(y_true[comb], y_pred[comb], pos_label=1, zero_division=0))
        return {
            "count": len(idxs),
            "recall": round(rec, 4),
            "f1_vs_au": round(f1_sub, 4),
            "mean_prob": round(float(y_prob[idxs].mean()), 4),
        }

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_tampered": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_tampered": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_tampered": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "precision_authentic": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "recall_authentic": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "f1_authentic": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "sample_count": int(len(y_true)),
        "splicing_Tp_D": subtype_recall("splicing_Tp_D"),
        "copy_move_Tp_S": subtype_recall("copy_move_Tp_S"),
    }


def train_one_arch(
    arch: str,
    train_items: list[dict],
    val_items: list[dict],
    test_items: list[dict],
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    img_size: int,
    seed: int,
    device: torch.device,
) -> dict:
    seed_all(seed)
    print(f"\n========== TRAINING {arch.upper()} (seed={seed}, epochs={epochs}, train={len(train_items)}, val={len(val_items)}) ==========", flush=True)

    train_tf = transforms.Compose([
        ForensicJPEGAug(prob=0.65, q_min=72, q_max=96),
        transforms.RandomResizedCrop(img_size, scale=(0.86, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_jpeg_tf = transforms.Compose([
        ForensicJPEGAug(prob=1.0, q_min=92, q_max=92),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_raw_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_loader = DataLoader(GroupedCasiaDataset(train_items, train_tf), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(GroupedCasiaDataset(val_items, eval_jpeg_tf), batch_size=64, shuffle=False, num_workers=0)
    test_jpeg_loader = DataLoader(GroupedCasiaDataset(test_items, eval_jpeg_tf), batch_size=64, shuffle=False, num_workers=0)
    test_raw_loader = DataLoader(GroupedCasiaDataset(test_items, eval_raw_tf), batch_size=64, shuffle=False, num_workers=0)

    model, _ = build_backbone(arch, num_classes=2, pretrained=True)
    # Regularized partial fine-tuning to balance forensic adaptation vs semantic overfitting
    if arch == "resnet18":
        for name, p in model.named_parameters():
            if not (name.startswith("layer3") or name.startswith("layer4") or name.startswith("fc")):
                p.requires_grad = False
        # Stronger dropout on head
        in_f = model.fc[1].in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.4), nn.Linear(in_f, 2))
    elif arch == "efficientnet_b0":
        for name, p in model.named_parameters():
            if not (
                name.startswith("features.5")
                or name.startswith("features.6")
                or name.startswith("features.7")
                or name.startswith("features.8")
                or name.startswith("classifier")
            ):
                p.requires_grad = False
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.4), nn.Linear(in_f, 2))

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: trainable={trainable_params:,} / total={total_params:,}", flush=True)

    model.to(device)
    n_au = sum(1 for x in train_items if x["label"] == 0)
    n_tp = len(train_items) - n_au
    w_cls = torch.tensor([(n_au + n_tp) / (2.0 * max(1, n_au)), (n_au + n_tp) / (2.0 * max(1, n_tp))], device=device)
    criterion = nn.CrossEntropyLoss(weight=w_cls, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    best_val_score = -1.0  # Composite: 0.5 * val_f1 + 0.5 * val_auc (strictly validation!)
    best_state = None
    best_epoch = 0
    no_improve = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sum, nb = 0.0, 0
        for xb, yb, _ in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            lg = model(xb)
            loss = criterion(lg, yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            nb += 1
        scheduler.step()

        v_lg, v_y, v_sub, _ = predict_loader(model, val_loader, device)
        v_loss = float(F.cross_entropy(torch.tensor(v_lg), torch.tensor(v_y)).item())
        v_prob = torch.softmax(torch.tensor(v_lg), dim=1)[:, 1].numpy()
        v_m = eval_detailed(v_y, v_prob, v_sub, 0.5)
        tr_loss = round(loss_sum / max(1, nb), 4)
        ep_sec = round(time.time() - ep_t0, 1)
        val_comp = 0.5 * v_m["f1_tampered"] + 0.5 * v_m["roc_auc"]

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": round(v_loss, 4),
            "val_acc": v_m["accuracy"],
            "val_f1": v_m["f1_tampered"],
            "val_auc": v_m["roc_auc"],
            "val_splicing_recall": v_m["splicing_Tp_D"]["recall"],
            "val_copymove_recall": v_m["copy_move_Tp_S"]["recall"],
            "epoch_seconds": ep_sec,
        })
        print(
            f"  [{arch}] Ep {epoch:2d}/{epochs} | tr_loss={tr_loss:.4f} val_loss={v_loss:.4f} "
            f"| val_acc={v_m['accuracy']:.4f} val_f1={v_m['f1_tampered']:.4f} val_auc={v_m['roc_auc']:.4f} "
            f"| spl={v_m['splicing_Tp_D']['recall']} cm={v_m['copy_move_Tp_S']['recall']} | {ep_sec}s",
            flush=True,
        )

        if val_comp > best_val_score + 1e-4:
            best_val_score = val_comp
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [{arch}] Early stopping at epoch {epoch} (best epoch {best_epoch}).", flush=True)
                break

    train_secs = round(time.time() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()

    # Validation-only Temperature Scaling
    val_lg, val_y, val_sub, _ = predict_loader(model, val_loader, device)
    val_prob_raw = torch.softmax(torch.tensor(val_lg), dim=1)[:, 1].numpy()
    temp_T = fit_temperature(val_lg, val_y)
    val_prob_cal = torch.softmax(torch.tensor(val_lg) / temp_T, dim=1)[:, 1].numpy()
    val_ece_raw, _ = compute_ece(val_y, val_prob_raw, 10)
    val_ece_cal, _ = compute_ece(val_y, val_prob_cal, 10)
    val_best_metrics = eval_detailed(val_y, val_prob_cal, val_sub, 0.5)

    # Save per-architecture checkpoint
    ckpt_name = f"casia_v2_{arch}_best.pt"
    ckpt_path = TRAINED_MODELS_DIR / ckpt_name
    model_version = f"casia2-{arch}-grouped-v2-{datetime.now(timezone.utc).strftime('%Y%m%d')}"
    torch.save({
        "arch": arch,
        "img_size": img_size,
        "class_names": ["authentic", "tampered"],
        "model_version": model_version,
        "pretrained_imagenet": True,
        "split_strategy": "source_grouped",
        "state_dict": best_state,
    }, ckpt_path)

    # ONE-TIME final evaluation on UNTOUCHED grouped test set
    test_lg, test_y, test_sub, infer_ms = predict_loader(model, test_jpeg_loader, device)
    test_raw_fmt_lg, test_raw_fmt_y, test_raw_fmt_sub, _ = predict_loader(model, test_raw_loader, device)

    t_prob_raw = torch.softmax(torch.tensor(test_lg), dim=1)[:, 1].numpy()
    t_prob_cal = torch.softmax(torch.tensor(test_lg) / temp_T, dim=1)[:, 1].numpy()
    t_orig_prob_cal = torch.softmax(torch.tensor(test_raw_fmt_lg) / temp_T, dim=1)[:, 1].numpy()

    raw_test_m = eval_detailed(test_y, t_prob_raw, test_sub, 0.5)
    cal_test_m = eval_detailed(test_y, t_prob_cal, test_sub, 0.5)
    orig_fmt_test_m = eval_detailed(test_raw_fmt_y, t_orig_prob_cal, test_raw_fmt_sub, 0.5)

    raw_ece, raw_bins = compute_ece(test_y, t_prob_raw, 10)
    cal_ece, cal_bins = compute_ece(test_y, t_prob_cal, 10)
    raw_brier = float(brier_score_loss(test_y, t_prob_raw))
    cal_brier = float(brier_score_loss(test_y, t_prob_cal))
    raw_nll = float(log_loss(test_y, np.clip(t_prob_raw, 1e-7, 1 - 1e-7)))
    cal_nll = float(log_loss(test_y, np.clip(t_prob_cal, 1e-7, 1 - 1e-7)))

    return {
        "arch": arch,
        "model_version": model_version,
        "checkpoint_path": str(ckpt_path),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "training_seconds": train_secs,
        "avg_inference_ms_per_img_cpu": infer_ms,
        "val_selection_score": round(best_val_score, 4),
        "val_metrics_best": val_best_metrics,
        "training_history": history,
        "test_metrics_jpeg92_raw": raw_test_m,
        "test_metrics_jpeg92_calibrated": cal_test_m,
        "test_metrics_original_format_calibrated": orig_fmt_test_m,
        "calibration": {
            "method": "temperature_scaling",
            "fit_split": "validation_only_grouped",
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
            "raw_bins": raw_bins,
            "calibrated_bins": cal_bins,
        },
        "_best_state": best_state,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train", type=int, default=3600, help="0 = full grouped train set; else class-balanced cap for CPU speed")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    tr_full = split_data["splits"]["train"]
    va_items = split_data["splits"]["val"]
    te_items = split_data["splits"]["test"]

    # Deterministic balanced subset ONLY if max_train > 0 (val & test always FULL grouped sets!)
    rng = random.Random(args.seed)
    if args.max_train > 0 and len(tr_full) > args.max_train:
        au_tr = [x for x in tr_full if x["label"] == 0]
        tp_tr = [x for x in tr_full if x["label"] == 1]
        rng.shuffle(au_tr)
        rng.shuffle(tp_tr)
        half = args.max_train // 2
        tr_items = au_tr[: min(half, len(au_tr))] + tp_tr[: min(half, len(tp_tr))]
        rng.shuffle(tr_items)
    else:
        tr_items = list(tr_full)

    print(f"[V2] Grouped Split Loaded | train={len(tr_items):,} (of {len(tr_full):,}) | val={len(va_items):,} | test={len(te_items):,} | device={device}", flush=True)

    # Train BOTH architectures on the EXACT SAME splits!
    res_r18 = train_one_arch("resnet18", tr_items, va_items, te_items, args.epochs, args.patience, args.batch_size, args.lr, args.img_size, args.seed, device)
    res_eff = train_one_arch("efficientnet_b0", tr_items, va_items, te_items, args.epochs, args.patience, args.batch_size, args.lr * 1.4, args.img_size, args.seed, device)

    # Select winner strictly on VALIDATION composite score (0.5*F1 + 0.5*AUC)!
    winner = res_r18 if res_r18["val_selection_score"] >= res_eff["val_selection_score"] else res_eff
    print(f"\n[WINNER SELECTED STRICTLY ON VALIDATION] {winner['arch'].upper()} | val_score={winner['val_selection_score']} | val_f1={winner['val_metrics_best']['f1_tampered']} | val_auc={winner['val_metrics_best']['roc_auc']}")

    # Save winner to canonical V2 checkpoint & calibration path (NEVER overwriting V1!)
    v2_ckpt_path = TRAINED_MODELS_DIR / "casia_forgery_grouped_v2.pt"
    torch.save({
        "arch": winner["arch"],
        "img_size": args.img_size,
        "class_names": ["authentic", "tampered"],
        "model_version": winner["model_version"],
        "pretrained_imagenet": True,
        "split_strategy": "source_grouped",
        "state_dict": winner["_best_state"],
    }, v2_ckpt_path)

    v2_cal_path = TRAINED_MODELS_DIR / "casia_v2_temperature_calibration.json"
    v2_cal_payload = {k: v for k, v in winner["calibration"].items() if not k.endswith("_bins")}
    v2_cal_payload["model_version"] = winner["model_version"]
    v2_cal_payload["arch"] = winner["arch"]
    v2_cal_path.write_text(json.dumps(v2_cal_payload, indent=2), encoding="utf-8")

    # Strip raw state_dicts before JSON serialization
    for d in (res_r18, res_eff):
        d.pop("_best_state", None)

    # Generate comparison figures
    plt.style.use("dark_background")

    # 1. Confusion matrices (ResNet18 vs EfficientNet-B0 on untouched grouped test set)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, r in zip(axes, (res_r18, res_eff)):
        cm = np.array(r["test_metrics_jpeg92_calibrated"]["confusion_matrix"])
        ax.imshow(cm, cmap="Purples", vmin=0, vmax=cm.max())
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Au", "Pred Tp"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True Au", "True Tp"])
        tm = r["test_metrics_jpeg92_calibrated"]
        tag = " [WINNER]" if r["arch"] == winner["arch"] else ""
        ax.set_title(f"{r['arch'].upper()}{tag}\nAcc={tm['accuracy']*100:.1f}% | F1={tm['f1_tampered']*100:.1f}% | AUC={tm['roc_auc']:.3f}", fontsize=10.5)
        for rr in range(2):
            for cc in range(2):
                ax.text(cc, rr, f"{cm[rr, cc]:,}", ha="center", va="center", fontsize=15, fontweight="bold",
                        color="white" if cm[rr, cc] > cm.max() * 0.45 else "#0F172A")
    fig.suptitle(f"CASIA 2.0 V2 Untouched Grouped Test Confusion Matrices (n={len(te_items):,})", fontsize=12, fontweight="bold", color="#22D3EE")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "casia_v2_confusion_matrix.png", dpi=150, facecolor="#0B0D14")
    plt.close(fig)

    # 2. Training & validation curves (both architectures overlaid)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for r, col in ((res_r18, "#06B6D4"), (res_eff, "#A78BFA")):
        eps = [h["epoch"] for h in r["training_history"]]
        axes[0].plot(eps, [h["train_loss"] for h in r["training_history"]], "--", color=col, alpha=0.6, label=f"{r['arch']} train")
        axes[0].plot(eps, [h["val_loss"] for h in r["training_history"]], "o-", color=col, label=f"{r['arch']} val")
        axes[1].plot(eps, [h["val_f1"] for h in r["training_history"]], "o-", color=col, label=f"{r['arch']} val F1")
        axes[1].plot(eps, [h["val_auc"] for h in r["training_history"]], "s--", color=col, alpha=0.7, label=f"{r['arch']} val AUC")
    axes[0].set_title("Loss Curves"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.2); axes[0].legend(fontsize=8)
    axes[1].set_title("Validation F1 & ROC-AUC"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score"); axes[1].grid(alpha=0.2); axes[1].legend(fontsize=8)
    fig.suptitle("CASIA 2.0 V2 Grouped-Split Architecture Comparison", fontsize=12, fontweight="bold", color="#22D3EE")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "casia_v2_training_curves.png", dpi=150, facecolor="#0B0D14")
    plt.close(fig)

    # 3. Winner reliability diagram (raw vs val-temperature scaled)
    wc = winner["calibration"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, bins_arr, label, ece_v, brier_v, col in [
        (axes[0], wc["raw_bins"], "Raw Softmax (T=1.0)", wc["test_ece_before"], wc["test_brier_before"], "#F43F5E"),
        (axes[1], wc["calibrated_bins"], f"Val-Calibrated (T={wc['temperature_T']:.2f})", wc["test_ece_after"], wc["test_brier_after"], "#06B6D4"),
    ]:
        ax.plot([0, 1], [0, 1], "--", color="#64748B", label="Perfect")
        xs = [b["mean_conf"] for b in bins_arr if b["count"] > 0]
        ys = [b["frac_pos"] for b in bins_arr if b["count"] > 0]
        ax.bar(xs, ys, width=0.075, alpha=0.45, color=col, edgecolor=col)
        ax.plot(xs, ys, "o-", color=col, linewidth=2, label="Empirical Tp frac")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.18)
        ax.set_xlabel("Predicted P(tampered)"); ax.set_ylabel("Empirical Fraction Tampered")
        ax.set_title(f"{winner['arch'].upper()} {label}\nECE={ece_v:.4f} | Brier={brier_v:.4f}")
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("CASIA 2.0 V2 Grouped Test Reliability Diagram", fontsize=12, fontweight="bold", color="#A78BFA")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "casia_v2_reliability_diagram.png", dpi=150, facecolor="#0B0D14")
    plt.close(fig)

    metrics_out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "device": str(device),
        "img_size": args.img_size,
        "split_file": str(SPLIT_JSON),
        "train_used": len(tr_items),
        "train_available": len(tr_full),
        "val_count": len(va_items),
        "test_count": len(te_items),
        "winner_arch": winner["arch"],
        "winner_model_version": winner["model_version"],
        "winner_checkpoint": str(v2_ckpt_path),
        "winner_selection_criterion": "0.5 * val_f1_tampered + 0.5 * val_roc_auc (strictly validation split)",
        "models": {"resnet18": res_r18, "efficientnet_b0": res_eff},
        "v1_reference_note": "V1 random split (n=270, 27.8% source-photo leakage) reported Acc=0.6741, F1=0.6641, AUC=0.7491, ECE=0.1965->0.0844. NOT directly comparable to leak-free grouped V2 test set!",
    }
    (REPORTS_DIR / "casia_v2_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    # Write Training & Evaluation Markdown Reports
    def _row(name, r):
        tm = r["test_metrics_jpeg92_calibrated"]
        return (
            f"| `{name}` | `{r['best_epoch']}` | `{r['val_metrics_best']['f1_tampered']:.4f}` | `{r['val_metrics_best']['roc_auc']:.4f}` "
            f"| **`{tm['accuracy']:.4f}`** | **`{tm['f1_tampered']:.4f}`** | **`{tm['roc_auc']:.4f}`** "
            f"| `{tm['splicing_Tp_D']['recall']:.4f}` | `{tm['copy_move_Tp_S']['recall']:.4f}` | `{r['calibration']['test_ece_after']:.4f}` | `{r['avg_inference_ms_per_img_cpu']}ms` |"
        )

    eval_md = [
        "# TRUEPIXEL — CASIA 2.0 V2 Evaluation Report (Leak-Free Grouped Split)",
        "",
        f"Generated: `{metrics_out['generated_at']}` | Winner (selected on val only): **`{winner['arch'].upper()}`** (`{winner['model_version']}`)",
        "",
        "> **Fair Comparison Notice:** V1 (`n=270` random split) had **27.8% source-photo leakage** between train and test. V2 is evaluated on the **untouched source-grouped test set** (`n=" + f"{len(te_items):,}" + "`). Their raw scores are therefore NOT directly apples-to-apples — V2 is the scientifically honest benchmark.",
        "",
        "## Architecture Comparison (Identical Grouped Splits, JPEG Q=92 Eval)",
        "",
        "| Arch | Best Ep | Val F1 | Val AUC | Test Acc | Test F1 | Test AUC | Splicing (`Tp_D`) Recall | Copy-Move (`Tp_S`) Recall | Cal ECE | CPU Inf |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("ResNet18", res_r18),
        _row("EfficientNet-B0", res_eff),
        "",
        "## Winner Detailed Confusion Matrix & Class-Wise Metrics",
        f"- **Confusion Matrix `[[TN, FP], [FN, TP]]` (JPEG Q=92):** `{winner['test_metrics_jpeg92_calibrated']['confusion_matrix']}`",
        f"- **Authentic:** Precision `{winner['test_metrics_jpeg92_calibrated']['precision_authentic']:.4f}` | Recall `{winner['test_metrics_jpeg92_calibrated']['recall_authentic']:.4f}` | F1 `{winner['test_metrics_jpeg92_calibrated']['f1_authentic']:.4f}`",
        f"- **Tampered:** Precision `{winner['test_metrics_jpeg92_calibrated']['precision_tampered']:.4f}` | Recall `{winner['test_metrics_jpeg92_calibrated']['recall_tampered']:.4f}` | F1 `{winner['test_metrics_jpeg92_calibrated']['f1_tampered']:.4f}`",
        f"- **Splicing (`Tp_D`):** Recall `{winner['test_metrics_jpeg92_calibrated']['splicing_Tp_D']['recall']:.4f}` | F1 vs Au `{winner['test_metrics_jpeg92_calibrated']['splicing_Tp_D']['f1_vs_au']:.4f}` (`n={winner['test_metrics_jpeg92_calibrated']['splicing_Tp_D']['count']}`)",
        f"- **Copy-Move (`Tp_S`):** Recall `{winner['test_metrics_jpeg92_calibrated']['copy_move_Tp_S']['recall']:.4f}` | F1 vs Au `{winner['test_metrics_jpeg92_calibrated']['copy_move_Tp_S']['f1_vs_au']:.4f}` (`n={winner['test_metrics_jpeg92_calibrated']['copy_move_Tp_S']['count']}`)",
        f"- **Original-format Test (`n={len(te_items):,}`):** Acc `{winner['test_metrics_original_format_calibrated']['accuracy']:.4f}` | F1 `{winner['test_metrics_original_format_calibrated']['f1_tampered']:.4f}` | AUC `{winner['test_metrics_original_format_calibrated']['roc_auc']:.4f}`",
        "",
        "## Validation-Only Temperature Scaling Calibration",
        f"- **Temperature `T`:** `{winner['calibration']['temperature_T']:.4f}` (fitted strictly on validation split)",
        f"- **Test ECE:** `{winner['calibration']['test_ece_before']:.4f}` → **`{winner['calibration']['test_ece_after']:.4f}`**",
        f"- **Test Brier:** `{winner['calibration']['test_brier_before']:.4f}` → **`{winner['calibration']['test_brier_after']:.4f}`**",
        f"- **Test NLL:** `{winner['calibration']['test_nll_before']:.4f}` → **`{winner['calibration']['test_nll_after']:.4f}`**",
        "",
        "## Visualizations",
        "- [`casia_v2_confusion_matrix.png`](casia_v2_confusion_matrix.png)",
        "- [`casia_v2_training_curves.png`](casia_v2_training_curves.png)",
        "- [`casia_v2_reliability_diagram.png`](casia_v2_reliability_diagram.png)",
    ]
    (REPORTS_DIR / "CASIA_V2_EVALUATION_REPORT.md").write_text("\n".join(eval_md), encoding="utf-8")

    train_md = [
        "# TRUEPIXEL — CASIA 2.0 V2 Training Report",
        "",
        f"- **Split File:** `reports/casia_grouped_split.json` (`seed={args.seed}`)",
        f"- **Train / Val / Test Used:** `{len(tr_items):,}` (of `{len(tr_full):,}` available) / `{len(va_items):,}` / `{len(te_items):,}`",
        f"- **Augmentations:** Forensic-safe `ForensicJPEGAug(p=0.65, Q=[72,96])`, `RandomResizedCrop(224, scale=(0.86,1.0))`, `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.15)`",
        f"- **Loss & Optimizer:** Class-weighted `CrossEntropyLoss(label_smoothing=0.05)`, `AdamW(weight_decay=3e-4)`, `CosineAnnealingLR`, `Dropout(0.4)`",
        f"- **ResNet18 training time:** `{res_r18['training_seconds']}s` (`{res_r18['epochs_completed']}` epochs, best ep `{res_r18['best_epoch']}`)",
        f"- **EfficientNet-B0 training time:** `{res_eff['training_seconds']}s` (`{res_eff['epochs_completed']}` epochs, best ep `{res_eff['best_epoch']}`)",
        f"- **Winner Checkpoint Saved:** `trained_models/casia_forgery_grouped_v2.pt` (V1 `casia_forgery_best.pt` preserved untouched!)",
    ]
    (REPORTS_DIR / "CASIA_V2_TRAINING_REPORT.md").write_text("\n".join(train_md), encoding="utf-8")

    print("\n[DONE] V2 training, evaluation, calibration, plots & reports saved!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
