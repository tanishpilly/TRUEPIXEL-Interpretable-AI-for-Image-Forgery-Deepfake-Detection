"""
TRUEPIXEL V2 — Multi-Generator Attribution Fine-Tuning Pipeline (Template).

Purpose:
  Provides a reproducible, source-aware fine-tuning scaffold for expanding
  generator attribution beyond the currently integrated Apache-2.0
  `NYUAD-ComNets/NYUAD_AI-generated_images_detector` checkpoint
  (which only covers DALL-E, Stable Diffusion, and Real).

Target class taxonomy (when licensed datasets are supplied locally or on GPU):
  0: real
  1: dalle (OpenAI DALL-E 2/3)
  2: stable_diffusion (SD 1.5 / SDXL / SD3)
  3: midjourney
  4: imagen (Google Imagen)
  5: flux (Black Forest Labs FLUX)
  6: other_ai

IMPORTANT SCIENTIFIC & SAFETY NOTES:
  - This script does NOT bundle datasets, download large corpora automatically,
    or claim pre-trained weights exist for Midjourney / Imagen / FLUX.
  - Always evaluate on STRICTLY held-out source/prompt/generator-version splits.
  - Run `--dry-run` first to verify directory layout, class balance, and leakage
    checks before starting GPU training.

Recommended dataset sources (verify current licenses before use):
  - Community Forensics (OwensLab, MIT metadata / non-commercial terms apply per source)
  - GenImage (research use)
  - AIGIBench (evaluation only — DO NOT train on its held-out test splits)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

TARGET_CLASSES = [
    "real",
    "dalle",
    "stable_diffusion",
    "midjourney",
    "imagen",
    "flux",
    "other_ai",
]


def scan_manifest(data_dir: Path) -> dict:
    """Inspect `<data_dir>/<split>/<class_name>/*` and check exact MD5 overlap across splits."""
    report = {"splits": {}, "cross_split_md5_overlap": 0}
    seen: dict[str, str] = {}
    overlap = 0
    for split in ("train", "val", "test"):
        sdir = data_dir / split
        if not sdir.exists():
            report["splits"][split] = {"present": False, "counts": {}}
            continue
        counts = Counter()
        for cls in TARGET_CLASSES:
            cdir = sdir / cls
            if not cdir.exists():
                continue
            for p in cdir.rglob("*"):
                if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"):
                    continue
                counts[cls] += 1
                digest = hashlib.md5(p.read_bytes()).hexdigest()
                if digest in seen and seen[digest] != split:
                    overlap += 1
                else:
                    seen[digest] = split
        report["splits"][split] = {"present": True, "counts": dict(counts), "total": sum(counts.values())}
    report["cross_split_md5_overlap"] = overlap
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="TRUEPIXEL multi-generator attribution fine-tuning template")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root folder containing train/val/test/<class>/")
    parser.add_argument("--backbone", default="google/vit-base-patch16-224-in21k", help="HF ViT/CLIP vision backbone")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--output-dir", type=Path, default=Path("trained_models/gen_attr_multiclass_candidate"))
    parser.add_argument("--dry-run", action="store_true", help="Inspect dataset & verify splits without training")
    args = parser.parse_args()

    print(f"Scanning dataset root: {args.data_dir}")
    report = scan_manifest(args.data_dir)
    print(json.dumps(report, indent=2))

    if report["cross_split_md5_overlap"] > 0:
        raise SystemExit(
            f"STOP: Detected {report['cross_split_md5_overlap']} exact duplicate image(s) crossing train/val/test splits."
        )

    if args.dry_run:
        print("Dry-run complete. No weights were created or modified.")
        return

    raise SystemExit(
        "Training execution intentionally requires verified multi-generator GPU datasets "
        "(zero fabricated checkpoints). Populate train/val/test/<class>/ on a >=16 GB VRAM GPU "
        "and wire the ImageFolder DataLoader + temperature calibration step before production use."
    )


if __name__ == "__main__":
    main()
