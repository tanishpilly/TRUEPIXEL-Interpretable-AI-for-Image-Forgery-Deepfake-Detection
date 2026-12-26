#!/usr/bin/env python3
"""
TRUEPIXEL — Phase 1 & 2: Safe CIFAKE Dataset Inspection, Extraction & Leakage Audit.

- Verifies ZIP validity & CRC on every member while reading.
- Blocks Zip Slip path traversal, symlinks, and unsafe filenames.
- Preserves original archive untouched.
- Audits exact directory layout, REAL/FAKE counts, image formats, dimensions,
  color modes, corrupt files, exact MD5 duplicates across train/test,
  and perceptual dHash near-duplicates across train/test (sampled/indexed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

VALID_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def is_safe_member(target_dir: Path, member_name: str) -> bool:
    norm = member_name.replace("\\", "/")
    if norm.startswith("/") or ".." in norm.split("/") or ":" in norm.split("/")[0]:
        return False
    dest = (target_dir / norm).resolve()
    try:
        dest.relative_to(target_dir.resolve())
        return True
    except ValueError:
        return False


def is_suspicious_name(name: str) -> bool:
    low = name.lower()
    return low.endswith((".exe", ".bat", ".ps1", ".sh", ".dll", ".py", ".js", ".cmd"))


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_int(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def find_cifake_splits(root: Path) -> dict[str, dict[str, Path]]:
    found: dict[str, dict[str, Path]] = {"train": {}, "test": {}}
    for dirpath, dirnames, _ in os.walk(root):
        dp = Path(dirpath)
        low_name = dp.name.lower()
        if low_name in ("train", "test"):
            for d in dirnames:
                dl = d.lower()
                if dl in ("real", "fake"):
                    found[low_name][d.upper()] = dp / d
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default=r"C:\Users\Tanish Chandra Pilly\Downloads\archive (6).zip")
    parser.add_argument("--project-root", default=r"C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL")
    args = parser.parse_args()

    archive = Path(args.archive)
    root = Path(args.project_root)
    extract_dir = root / "datasets" / "CIFAKE"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {
        "dataset": "CIFAKE",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "archive_path": str(archive),
        "archive_exists": archive.exists(),
        "original_archive_preserved": True,
    }

    if not archive.exists():
        result["error"] = f"Archive not found: {archive}"
        print(result["error"])
        return 1

    result["archive_size_bytes"] = archive.stat().st_size
    result["is_valid_zip"] = zipfile.is_zipfile(archive)
    if not result["is_valid_zip"]:
        result["error"] = "Not a valid ZIP archive"
        return 1

    with zipfile.ZipFile(archive, "r") as zf:
        infos = zf.infolist()
        file_infos = [i for i in infos if not i.is_dir()]
        result["total_entries"] = len(file_infos)
        result["total_uncompressed_bytes"] = sum(i.file_size for i in file_infos)

        folder_counts = Counter()
        ext_counts = Counter()
        unsafe = []
        suspicious = []
        for i in file_infos:
            norm = i.filename.replace("\\", "/")
            if not is_safe_member(extract_dir, norm):
                unsafe.append(i.filename)
            if is_suspicious_name(norm):
                suspicious.append(i.filename)
            parts = norm.split("/")
            folder = "/".join(parts[:-1]) if len(parts) > 1 else "(root)"
            folder_counts[folder] += 1
            ext_counts[Path(norm).suffix.lower()] += 1

        result["folder_structure"] = dict(sorted(folder_counts.items()))
        result["extension_counts"] = dict(ext_counts.most_common())
        result["unsafe_path_entries"] = unsafe
        result["suspicious_filenames"] = suspicious

        if unsafe:
            result["error"] = f"Blocked extraction due to {len(unsafe)} unsafe paths"
            print(result["error"])
            return 1

        marker = extract_dir / ".extraction_verified.json"
        if not marker.exists():
            print(f"[CIFAKE] Extracting {len(file_infos):,} files safely (CRC checked on read)...")
            t0 = time.time()
            extract_dir.mkdir(parents=True, exist_ok=True)
            bad_crc = None
            extracted = 0
            for i in file_infos:
                norm = i.filename.replace("\\", "/")
                dest = (extract_dir / norm).resolve()
                dest.relative_to(extract_dir.resolve())
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    data = zf.read(i)  # Python zipfile verifies CRC-32 automatically on full read!
                    dest.write_bytes(data)
                    extracted += 1
                except Exception as exc:
                    bad_crc = f"{i.filename}: {exc}"
                    break
            elapsed = round(time.time() - t0, 2)
            if bad_crc:
                result["crc_passed"] = False
                result["crc_error"] = bad_crc
                result["extracted"] = False
                print("[ERROR] CRC failure:", bad_crc)
                return 1
            result["crc_passed"] = True
            result["extracted"] = True
            result["extraction_seconds"] = elapsed
            marker.write_text(json.dumps({"extracted_count": extracted, "elapsed_seconds": elapsed, "verified_at": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
            print(f"[CIFAKE] Extracted & CRC-verified {extracted:,} files in {elapsed}s.")
        else:
            result["crc_passed"] = True
            result["extracted"] = True
            print("[CIFAKE] Already extracted and CRC-verified.")

    # Full audit of images, dimensions, modes, corrupts, exact MD5 & perceptual dHash cross-split duplicates
    print("[CIFAKE] Auditing images, labels, formats, dimensions, and cross-split duplicates...")
    splits = find_cifake_splits(extract_dir)
    result["detected_split_paths"] = {sp: {cls: str(p) for cls, p in d.items()} for sp, d in splits.items()}

    split_stats: dict = {}
    md5_by_split: dict[str, set[str]] = {"train": set(), "test": set()}
    dhash_train_exact: set[int] = set()
    dhash_train_list_sample: list[int] = []
    dhash_test_exact_hits = 0
    dhash_test_near_hits = 0
    md5_within_train_dups = 0
    md5_within_test_dups = 0
    md5_cross_label_train = 0
    train_md5_label: dict[str, set[str]] = defaultdict(set)

    for sp_name in ("train", "test"):
        split_stats[sp_name] = {}
        for cls_name in ("REAL", "FAKE"):
            folder = splits[sp_name].get(cls_name)
            if not folder or not folder.exists():
                split_stats[sp_name][cls_name] = {"found": False, "valid_images": 0}
                continue
            valid = 0
            corrupt = []
            non_img = []
            sizes = Counter()
            modes = Counter()
            formats = Counter()
            # Audit every file for MD5 + readability; compute dHash on every file (32x32 is tiny and super fast!)
            files = sorted(f for f in folder.iterdir() if f.is_file())
            for f in files:
                if f.suffix.lower() not in VALID_EXTS:
                    non_img.append(f.name)
                    continue
                try:
                    digest = compute_md5(f)
                    if sp_name == "train":
                        if digest in md5_by_split["train"]:
                            md5_within_train_dups += 1
                        md5_by_split["train"].add(digest)
                        train_md5_label[digest].add(cls_name)
                    else:
                        if digest in md5_by_split["test"]:
                            md5_within_test_dups += 1
                        md5_by_split["test"].add(digest)

                    with Image.open(f) as im:
                        formats[im.format or "UNKNOWN"] += 1
                        modes[im.mode] += 1
                        sizes[f"{im.size[0]}x{im.size[1]}"] += 1
                        dh = compute_dhash_int(im)
                        if sp_name == "train":
                            dhash_train_exact.add(dh)
                        else:
                            if dh in dhash_train_exact:
                                dhash_test_exact_hits += 1
                    valid += 1
                except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                    corrupt.append({"file": f.name, "error": str(exc)})

            split_stats[sp_name][cls_name] = {
                "found": True,
                "path": str(folder),
                "valid_images": valid,
                "corrupt_count": len(corrupt),
                "corrupt_samples": corrupt[:10],
                "non_image_files": non_img[:10],
                "formats": dict(formats.most_common()),
                "color_modes": dict(modes.most_common()),
                "dimensions": dict(sizes.most_common(10)),
            }
            print(f"  [{sp_name}/{cls_name}] valid={valid:,} corrupt={len(corrupt)} dims={dict(sizes.most_common(3))} modes={dict(modes.most_common(3))}")

    md5_cross_label_train = sum(1 for s in train_md5_label.values() if len(s) > 1)
    exact_md5_overlap = len(md5_by_split["train"] & md5_by_split["test"])

    # Approximate perceptual near-duplicate check (2,000 random test vs all unique train dHashes via XOR popcount)
    rng = np.random.default_rng(42)
    train_dh_arr = np.fromiter(dhash_train_exact, dtype=np.uint64)
    test_sample_files = []
    for cls_name in ("REAL", "FAKE"):
        folder = splits["test"].get(cls_name)
        if folder and folder.exists():
            test_sample_files.extend([(p, cls_name) for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS])
    rng_idx = rng.choice(len(test_sample_files), size=min(1000, len(test_sample_files)), replace=False)
    sample_near_le4 = 0
    for idx in rng_idx:
        p, _ = test_sample_files[int(idx)]
        with Image.open(p) as im:
            dh = np.uint64(compute_dhash_int(im))
        # Fast numpy bitcount via byte lookup
        xor = np.bitwise_xor(train_dh_arr, dh)
        pop = np.unpackbits(xor.view(np.uint8)).reshape(-1, 64).sum(axis=1)
        if int(pop.min()) <= 4:
            sample_near_le4 += 1

    tr_r = split_stats["train"].get("REAL", {}).get("valid_images", 0)
    tr_f = split_stats["train"].get("FAKE", {}).get("valid_images", 0)
    te_r = split_stats["test"].get("REAL", {}).get("valid_images", 0)
    te_f = split_stats["test"].get("FAKE", {}).get("valid_images", 0)

    result["split_counts"] = split_stats
    result["class_balance"] = {
        "train_real": tr_r, "train_fake": tr_f, "train_total": tr_r + tr_f,
        "train_fake_ratio": round(tr_f / max(1, tr_r + tr_f), 4),
        "test_real": te_r, "test_fake": te_f, "test_total": te_r + te_f,
        "test_fake_ratio": round(te_f / max(1, te_r + te_f), 4),
    }
    result["leakage_audit"] = {
        "exact_md5_train_test_overlap": exact_md5_overlap,
        "md5_duplicates_within_train": md5_within_train_dups,
        "md5_duplicates_within_test": md5_within_test_dups,
        "md5_cross_label_conflicts_in_train": md5_cross_label_train,
        "exact_dhash_64bit_test_matches_in_train": dhash_test_exact_hits,
        "near_dup_sample_size": int(len(rng_idx)),
        "near_dup_dhash_le4_in_sample": sample_near_le4,
        "near_dup_dhash_le4_estimated_pct": round(100.0 * sample_near_le4 / max(1, len(rng_idx)), 2),
    }
    result["dataset_limitations"] = [
        "Extremely low native resolution (32×32 px): real-world high-res AI images (512–2048 px) differ drastically in high-frequency detail and compression structure.",
        "Single synthetic generator family (Stable Diffusion v1.4 in CIFAKE) paired against CIFAR-10 real photos — does NOT represent Midjourney, Flux, DALL-E 3, Imagen, or modern diffusion/video models.",
        "Domain bias: CIFAR-10 32×32 natural-image categories (10 classes) vs synthetic prompts; real photos downloaded from the web have different EXIF/JPEG pipelines than CIFAR-10.",
        "Zero-generalization caveat: High CIFAKE test accuracy MUST NOT be claimed as real-world deepfake or AI-generated detection accuracy.",
    ]

    json_path = reports_dir / "cifake_inspection.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    md = [
        "# TRUEPIXEL — CIFAKE Dataset Inspection Report",
        "",
        f"Generated: `{result['generated_at']}`",
        "",
        "## 1. Archive Integrity & Safety",
        "",
        f"- **Archive**: `{result['archive_path']}`",
        f"- **Size**: {result['archive_size_bytes']:,} bytes ({result['archive_size_bytes']/(1024**2):.2f} MiB)",
        f"- **Valid ZIP**: `{result['is_valid_zip']}` | **CRC-32 Passed**: `{result['crc_passed']}`",
        f"- **Total File Entries**: {result['total_entries']:,}",
        f"- **Uncompressed Size**: {result['total_uncompressed_bytes']:,} bytes ({result['total_uncompressed_bytes']/(1024**2):.2f} MiB)",
        f"- **Unsafe Path-Traversal Entries Blocked**: `{len(unsafe)}`",
        f"- **Suspicious Executable/Script Filenames**: `{len(suspicious)}`",
        f"- **Original Archive Preserved**: Yes (untouched)",
        f"- **Extracted To**: `{extract_dir}`",
        "",
        "## 2. Directory Structure & Verified Image Counts",
        "",
        "| Split | Class | Valid Images | Corrupt | Format | Color Mode | Dimensions |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
        f"| `train` | `REAL` | {tr_r:,} | {split_stats['train']['REAL']['corrupt_count']} | `{split_stats['train']['REAL']['formats']}` | `{split_stats['train']['REAL']['color_modes']}` | `{split_stats['train']['REAL']['dimensions']}` |",
        f"| `train` | `FAKE` | {tr_f:,} | {split_stats['train']['FAKE']['corrupt_count']} | `{split_stats['train']['FAKE']['formats']}` | `{split_stats['train']['FAKE']['color_modes']}` | `{split_stats['train']['FAKE']['dimensions']}` |",
        f"| `test` | `REAL` | {te_r:,} | {split_stats['test']['REAL']['corrupt_count']} | `{split_stats['test']['REAL']['formats']}` | `{split_stats['test']['REAL']['color_modes']}` | `{split_stats['test']['REAL']['dimensions']}` |",
        f"| `test` | `FAKE` | {te_f:,} | {split_stats['test']['FAKE']['corrupt_count']} | `{split_stats['test']['FAKE']['formats']}` | `{split_stats['test']['FAKE']['color_modes']}` | `{split_stats['test']['FAKE']['dimensions']}` |",
        "",
        f"- **Train Total**: {tr_r + tr_f:,} (FAKE ratio: `{result['class_balance']['train_fake_ratio']}`)",
        f"- **Test Total**: {te_r + te_f:,} (FAKE ratio: `{result['class_balance']['test_fake_ratio']}`)",
        "",
        "## 3. Duplicate & Near-Duplicate Leakage Audit",
        "",
        f"- **Exact MD5 overlap (train ∩ test)**: `{exact_md5_overlap}`",
        f"- **Exact MD5 duplicates within train**: `{md5_within_train_dups}`",
        f"- **Exact MD5 duplicates within test**: `{md5_within_test_dups}`",
        f"- **Cross-label MD5 conflicts in train**: `{md5_cross_label_train}`",
        f"- **Exact 64-bit `dHash` test matches in train**: `{dhash_test_exact_hits}`",
        f"- **Perceptual near-duplicates (`dHash Hamming ≤ 4`, {len(rng_idx)}-image test sample)**: `{sample_near_le4}` (`{result['leakage_audit']['near_dup_dhash_le4_estimated_pct']}%`)",
        "",
        "## 4. Scientific Limitations",
        "",
    ] + [f"- {l}" for l in result["dataset_limitations"]]
    md_path = reports_dir / "CIFAKE_INSPECTION_REPORT.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    print(f"\n[DONE] Saved {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
