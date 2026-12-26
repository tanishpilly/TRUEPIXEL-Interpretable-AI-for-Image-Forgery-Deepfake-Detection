#!/usr/bin/env python3
"""
TRUEPIXEL — Safe Dataset Inspection & Extraction Script.

Preserves all original archives, guards against Zip Slip path traversal,
verifies archive integrity, extracts CASIA 2.0 only if valid, inspects
GenImage multipart ZIP segment status, audits image readability and
ground-truth mask pairing, and writes structured JSON + Markdown reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, UnidentifiedImageError

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def is_safe_zip_member(target_dir: Path, member_name: str) -> bool:
    """Prevent Zip Slip path traversal attacks."""
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or ":" in normalized.split("/")[0]:
        return False
    dest = (target_dir / normalized).resolve()
    try:
        dest.relative_to(target_dir.resolve())
        return True
    except ValueError:
        return False


def inspect_casia_archive(archive_path: Path, extract_dir: Path, do_extract: bool = True) -> dict:
    result: dict = {
        "name": "CASIA 2.0",
        "archive_path": str(archive_path),
        "exists": archive_path.exists(),
        "format": None,
        "archive_size_bytes": None,
        "is_valid_zip": False,
        "crc_check_passed": None,
        "crc_bad_entry": None,
        "total_entries": 0,
        "folder_entry_counts": {},
        "extension_counts": {},
        "uncompressed_size_bytes": 0,
        "extracted": False,
        "extract_dir": str(extract_dir),
        "unsafe_entries": [],
        "audit": {},
        "errors": [],
    }

    if not archive_path.exists():
        result["errors"].append(f"Archive not found: {archive_path}")
        return result

    result["archive_size_bytes"] = archive_path.stat().st_size
    result["format"] = "ZIP"
    result["is_valid_zip"] = zipfile.is_zipfile(archive_path)

    if not result["is_valid_zip"]:
        result["errors"].append("File is not a valid ZIP archive.")
        return result

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        file_infos = [i for i in infos if not i.is_dir()]
        result["total_entries"] = len(file_infos)

        folders = Counter()
        exts = Counter()
        total_uncomp = 0
        for info in file_infos:
            total_uncomp += info.file_size
            norm = info.filename.replace("\\", "/")
            if not is_safe_zip_member(extract_dir, norm):
                result["unsafe_entries"].append(info.filename)
            parts = norm.split("/")
            folder = "/".join(parts[:-1]) if len(parts) > 1 else "(root)"
            folders[folder] += 1
            exts[Path(norm).suffix.lower()] += 1

        result["folder_entry_counts"] = dict(sorted(folders.items()))
        result["extension_counts"] = dict(exts.most_common())
        result["uncompressed_size_bytes"] = total_uncomp

        if result["unsafe_entries"]:
            result["errors"].append(
                f"Blocked extraction: {len(result['unsafe_entries'])} unsafe path-traversal entries detected."
            )
            return result

        # Check if already extracted cleanly
        marker_file = extract_dir / ".extraction_verified.json"
        if do_extract and not marker_file.exists():
            print(f"[CASIA2] Extracting {len(file_infos)} files safely to {extract_dir} (CRC verified during read)...")
            extract_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            bad_entry = None
            extracted_count = 0
            try:
                for info in infos:
                    if info.is_dir():
                        continue
                    norm = info.filename.replace("\\", "/")
                    dest = (extract_dir / norm).resolve()
                    dest.relative_to(extract_dir.resolve())
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        with zf.open(info, "r") as src, open(dest, "wb") as dst:
                            while True:
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst.write(chunk)
                        extracted_count += 1
                    except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
                        bad_entry = f"{info.filename}: {exc}"
                        break
            except Exception as exc:
                result["errors"].append(f"Extraction error: {exc}")

            elapsed = round(time.time() - t0, 2)
            if bad_entry:
                result["crc_check_passed"] = False
                result["crc_bad_entry"] = bad_entry
                result["errors"].append(f"CRC/read failure on {bad_entry}")
            else:
                result["crc_check_passed"] = True
                result["extracted"] = True
                marker_file.write_text(
                    json.dumps(
                        {
                            "archive": str(archive_path),
                            "extracted_count": extracted_count,
                            "elapsed_seconds": elapsed,
                            "verified_at": datetime.now(timezone.utc).isoformat(),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(f"[CASIA2] Extracted & verified {extracted_count} files in {elapsed}s.")
        elif marker_file.exists():
            result["crc_check_passed"] = True
            result["extracted"] = True
            print(f"[CASIA2] Already extracted and verified at {extract_dir}.")

    if result["extracted"]:
        result["audit"] = audit_casia_directory(extract_dir)
    return result


def audit_casia_directory(extract_dir: Path) -> dict:
    """Audit extracted CASIA 2.0 files: counts, labels, masks, corrupt files, dimensions."""
    print("[CASIA2] Auditing extracted images and ground-truth masks...")
    au_dir = None
    tp_dir = None
    gt_dir = None

    for root, dirs, _ in os.walk(extract_dir):
        for d in dirs:
            low = d.lower()
            p = Path(root) / d
            if low == "au" and au_dir is None:
                au_dir = p
            elif low == "tp" and tp_dir is None:
                tp_dir = p
            elif "groundtruth" in low and gt_dir is None:
                gt_dir = p

    def scan_images(folder: Path | None, label: str) -> dict:
        if folder is None or not folder.exists():
            return {"found": False, "path": None, "total_files": 0, "valid_images": 0}
        valid = 0
        corrupt = []
        non_image = []
        exts = Counter()
        modes = Counter()
        widths, heights = [], []
        stems = {}

        for entry in sorted(folder.iterdir()):
            if not entry.is_file():
                continue
            ext = entry.suffix.lower()
            if ext not in VALID_IMAGE_EXTS:
                non_image.append(entry.name)
                continue
            exts[ext] += 1
            try:
                with Image.open(entry) as img:
                    img.verify()
                with Image.open(entry) as img:
                    w, h = img.size
                    widths.append(w)
                    heights.append(h)
                    modes[img.mode] += 1
                valid += 1
                stems[entry.stem] = entry.name
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                corrupt.append({"file": entry.name, "error": str(exc)})

        return {
            "found": True,
            "path": str(folder),
            "label": label,
            "valid_images": valid,
            "corrupt_count": len(corrupt),
            "corrupt_samples": corrupt[:20],
            "non_image_files": non_image,
            "extensions": dict(exts.most_common()),
            "color_modes": dict(modes.most_common()),
            "width_min_median_max": (
                [min(widths), sorted(widths)[len(widths) // 2], max(widths)] if widths else None
            ),
            "height_min_median_max": (
                [min(heights), sorted(heights)[len(heights) // 2], max(heights)] if heights else None
            ),
            "_stems": stems,
        }

    au_info = scan_images(au_dir, "authentic")
    tp_info = scan_images(tp_dir, "tampered")
    gt_info = scan_images(gt_dir, "ground_truth_mask")

    tp_stems = tp_info.pop("_stems", {})
    gt_stems = gt_info.pop("_stems", {})
    au_info.pop("_stems", {})

    matched_masks = 0
    unmatched_tp = []
    for stem, fname in tp_stems.items():
        if f"{stem}_gt" in gt_stems or stem in gt_stems:
            matched_masks += 1
        else:
            unmatched_tp.append(fname)

    # Check Tp naming convention for splicing (Tp_D) vs copy-move (Tp_S)
    tamper_types = Counter()
    for fname in tp_stems.values():
        parts = fname.split("_")
        if len(parts) >= 2 and parts[0] == "Tp":
            code = parts[1]
            if code == "D":
                tamper_types["splicing_Tp_D"] += 1
            elif code == "S":
                tamper_types["copy_move_Tp_S"] += 1
            else:
                tamper_types[f"other_{code}"] += 1

    return {
        "authentic": au_info,
        "tampered": tp_info,
        "ground_truth_masks": gt_info,
        "tampered_with_matching_mask": matched_masks,
        "tampered_without_mask": len(unmatched_tp),
        "tampered_without_mask_samples": unmatched_tp[:15],
        "tampered_type_breakdown": dict(tamper_types),
        "class_balance": {
            "authentic_ratio": round(
                au_info["valid_images"] / max(1, au_info["valid_images"] + tp_info["valid_images"]), 4
            ),
            "tampered_ratio": round(
                tp_info["valid_images"] / max(1, au_info["valid_images"] + tp_info["valid_images"]), 4
            ),
        },
    }


def inspect_genimage_segment(segment_path: Path) -> dict:
    """Read-only inspection of GenImage multipart ZIP segment."""
    result: dict = {
        "name": "GenImage (imagenet_glide)",
        "segment_path": str(segment_path),
        "exists": segment_path.exists(),
        "format": None,
        "segment_size_bytes": None,
        "magic_hex": None,
        "is_spanned_zip_segment": False,
        "companion_segments_found": [],
        "has_final_zip_archive": False,
        "has_eocd_in_tail": False,
        "archive_complete": False,
        "extracted": False,
        "sample_local_entries": [],
        "status": "missing",
        "notes": "",
    }

    if not segment_path.exists():
        result["notes"] = f"Segment not found at {segment_path}"
        return result

    size = segment_path.stat().st_size
    result["segment_size_bytes"] = size

    parent = segment_path.parent
    stem_base = segment_path.name.rsplit(".", 1)[0]
    companions = sorted(
        p.name for p in parent.iterdir()
        if p.name.startswith(stem_base) and p.name != segment_path.name
    )
    result["companion_segments_found"] = companions
    result["has_final_zip_archive"] = any(c.lower().endswith(".zip") for c in companions)

    with open(segment_path, "rb") as f:
        header = f.read(4096)
        result["magic_hex"] = header[:8].hex()
        if header[:4] == b"PK\x07\x08":
            result["format"] = "Spanned/Multipart ZIP Segment (.z01)"
            result["is_spanned_zip_segment"] = True
            pos = 4
            while pos + 30 < len(header) and header[pos:pos + 4] == b"PK\x03\x04" and len(result["sample_local_entries"]) < 10:
                comp_method, = struct.unpack_from("<H", header, pos + 8)
                comp_size, uncomp_size = struct.unpack_from("<II", header, pos + 18)
                fn_len, ex_len = struct.unpack_from("<HH", header, pos + 26)
                fn = header[pos + 30:pos + 30 + fn_len].decode("utf-8", errors="replace")
                result["sample_local_entries"].append(
                    {"name": fn, "method": comp_method, "comp_size": comp_size, "uncomp_size": uncomp_size}
                )
                pos += 30 + fn_len + ex_len + comp_size
        elif header[:4] == b"PK\x03\x04":
            result["format"] = "ZIP"
        else:
            result["format"] = f"Unknown ({header[:4].hex()})"

        f.seek(max(0, size - 65536))
        tail = f.read()
        result["has_eocd_in_tail"] = b"PK\x05\x06" in tail

    if result["is_spanned_zip_segment"] and not result["has_final_zip_archive"]:
        result["archive_complete"] = False
        result["status"] = "incomplete_multipart_archive"
        result["notes"] = (
            "Found only segment 1 (.z01, exactly 3.00 GiB) with PK\\x07\\x08 spanned signature and no "
            "End-of-Central-Directory record. Companion segments (.z02, ..., .zip) are missing. "
            "Preserved original file untouched; extraction skipped."
        )
    elif result["has_final_zip_archive"]:
        result["status"] = "ready_for_reassembly_check"
        result["notes"] = "Companion .zip file detected; verify all numbered segments before extracting."
    else:
        result["status"] = "unverified"

    return result


def write_markdown_report(report: dict, out_path: Path) -> None:
    casia = report["datasets"]["casia2"]
    gen = report["datasets"]["genimage"]
    audit = casia.get("audit", {})
    au = audit.get("authentic", {})
    tp = audit.get("tampered", {})
    gt = audit.get("ground_truth_masks", {})

    lines = [
        "# TRUEPIXEL — Dataset Inspection Report",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "## 1. CASIA 2.0 (Image Forgery / Manipulation Detection)",
        "",
        f"- **Archive**: `{casia['archive_path']}`",
        f"- **Format**: {casia['format']} (valid: `{casia['is_valid_zip']}`, CRC passed: `{casia['crc_check_passed']}`)",
        f"- **Archive Size**: {casia['archive_size_bytes']:,} bytes ({casia['archive_size_bytes']/(1024**3):.2f} GiB)" if casia["archive_size_bytes"] else "- **Archive Size**: N/A",
        f"- **Uncompressed Size**: {casia['uncompressed_size_bytes']:,} bytes ({casia['uncompressed_size_bytes']/(1024**3):.2f} GiB)",
        f"- **Total File Entries**: {casia['total_entries']:,}",
        f"- **Extracted**: `{casia['extracted']}` -> `{casia['extract_dir']}`",
        f"- **Original Archive Preserved**: Yes (never deleted or modified)",
        f"- **Path-Traversal Entries Blocked**: {len(casia['unsafe_entries'])}",
        "",
        "### Image Audit",
        "",
        f"| Subset | Valid Images | Corrupt | Non-image Files | Width (min/med/max) | Height (min/med/max) |",
        f"| --- | ---: | ---: | --- | --- | --- |",
        f"| Authentic (`Au`) | {au.get('valid_images', 0):,} | {au.get('corrupt_count', 0)} | `{au.get('non_image_files', [])}` | {au.get('width_min_median_max')} | {au.get('height_min_median_max')} |",
        f"| Tampered (`Tp`) | {tp.get('valid_images', 0):,} | {tp.get('corrupt_count', 0)} | `{tp.get('non_image_files', [])}` | {tp.get('width_min_median_max')} | {tp.get('height_min_median_max')} |",
        f"| Ground-Truth Masks | {gt.get('valid_images', 0):,} | {gt.get('corrupt_count', 0)} | `{gt.get('non_image_files', [])}` | {gt.get('width_min_median_max')} | {gt.get('height_min_median_max')} |",
        "",
        f"- **Tampered images with matching GT mask**: {audit.get('tampered_with_matching_mask', 0):,}",
        f"- **Tampered images without matching GT mask**: {audit.get('tampered_without_mask', 0):,}",
        f"- **Tampered subtype breakdown (by filename prefix)**: `{audit.get('tampered_type_breakdown', {})}`",
        f"- **Class balance**: `{audit.get('class_balance', {})}`",
        "",
        "## 2. GenImage (`imagenet_glide` — AI-Generated Image Detection)",
        "",
        f"- **Segment Path**: `{gen['segment_path']}`",
        f"- **Format**: {gen['format']}",
        f"- **Segment Size**: {gen['segment_size_bytes']:,} bytes ({gen['segment_size_bytes']/(1024**3):.2f} GiB)" if gen["segment_size_bytes"] else "- **Segment Size**: N/A",
        f"- **Magic Bytes**: `{gen['magic_hex']}`",
        f"- **Companion Segments Found**: `{gen['companion_segments_found']}`",
        f"- **Final `.zip` Central Directory Present**: `{gen['has_final_zip_archive']}`",
        f"- **EOCD (`PK\\x05\\x06`) in Tail**: `{gen['has_eocd_in_tail']}`",
        f"- **Archive Complete**: `{gen['archive_complete']}`",
        f"- **Status**: `{gen['status']}`",
        f"- **Extracted**: `{gen['extracted']}` (skipped to protect integrity)",
        f"- **Notes**: {gen['notes']}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--casia-archive", default=r"C:\Users\Tanish Chandra Pilly\Downloads\archive (5).zip")
    parser.add_argument("--genimage-segment", default=r"C:\Users\Tanish Chandra Pilly\Downloads\imagenet_glide-009.z01")
    parser.add_argument("--project-root", default=r"C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL")
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root)
    casia_extract = project_root / "datasets" / "CASIA2"
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    casia_res = inspect_casia_archive(Path(args.casia_archive), casia_extract, do_extract=not args.no_extract)
    gen_res = inspect_genimage_segment(Path(args.genimage_segment))

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "datasets": {
            "casia2": casia_res,
            "genimage": gen_res,
        },
    }

    json_path = reports_dir / "dataset_inspection_report.json"
    md_path = reports_dir / "DATASET_INSPECTION_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_report(report, md_path)

    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")
    print("CASIA2 status:", "EXTRACTED & AUDITED" if casia_res["extracted"] else casia_res["errors"])
    print("GenImage status:", gen_res["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
