"""
TRUEPIXEL — Storage Guard, Bounded Temp Uploads & Disk Health Diagnostics.

Prevents disk-space exhaustion on constrained persistent volumes (e.g., 500 MB Railway Trial /data):
  - Streams large uploads in 1 MB chunks to ephemeral temp directories (never RAM, never /data).
  - Enforces hard byte limits (HTTP 413) and pre-flight free-space checks (HTTP 507).
  - Guarantees cleanup via `try/finally` on success, error, timeout, or client disconnect.
  - Exposes disk & temp-storage metrics WITHOUT leaking absolute host filesystem paths.
  - Safely reclaims stale raw video blobs & expired temp dirs without touching DB rows,
    investigation history, PDF reports, or small evidence thumbnails.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

VIDEO_RAW_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
TEMP_DIR_PREFIXES = ("tpx_vid_", "tpx_aud_", "tpx_ort_sub_")
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB


class PayloadTooLargeError(Exception):
    """Raised when an upload exceeds the configured byte limit (maps to HTTP 413)."""


class InsufficientStorageError(Exception):
    """Raised when available disk space is below safe operating headroom (maps to HTTP 507)."""


def _dir_stats(path: Path) -> tuple[int, int]:
    """Return (total_bytes, file_count) for `path`, safely ignoring missing/unreadable entries."""
    total_bytes = 0
    file_count = 0
    if not path.exists():
        return 0, 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = os.path.join(root, fname)
            try:
                total_bytes += os.path.getsize(fpath)
                file_count += 1
            except OSError:
                continue
    return total_bytes, file_count


def _fs_stats(path: Path) -> dict[str, Any]:
    target = path if path.exists() else path.parent
    usage = shutil.disk_usage(str(target))
    total = int(usage.total)
    used = int(usage.used)
    free = int(usage.free)
    used_pct = round((used / total) * 100.0, 2) if total > 0 else 0.0
    out: dict[str, Any] = {
        "total_mb": round(total / (1024.0 * 1024.0), 2),
        "used_mb": round(used / (1024.0 * 1024.0), 2),
        "free_mb": round(free / (1024.0 * 1024.0), 2),
        "used_pct": used_pct,
    }
    if hasattr(os, "statvfs"):
        try:
            stv = os.statvfs(str(target))
            if stv.f_files > 0:
                out["inodes_total"] = int(stv.f_files)
                out["inodes_free"] = int(stv.f_favail)
        except OSError:
            pass
    return out


def _temp_video_stats(extra_temp_dir: Path | None = None) -> tuple[int, int]:
    """Count active `tpx_vid_*` / `tpx_ort_sub_*` temp bytes in OS temp dir (+ optional runtime temp)."""
    total_bytes = 0
    file_count = 0
    roots = {Path(tempfile.gettempdir())}
    if extra_temp_dir is not None:
        roots.add(extra_temp_dir)
    for root in roots:
        if not root.exists():
            continue
        try:
            for entry in root.iterdir():
                if entry.name.startswith(TEMP_DIR_PREFIXES):
                    if entry.is_dir():
                        b, c = _dir_stats(entry)
                        total_bytes += b
                        file_count += c
                    elif entry.is_file():
                        try:
                            total_bytes += entry.stat().st_size
                            file_count += 1
                        except OSError:
                            pass
        except OSError:
            continue
    return total_bytes, file_count


def ensure_free_space(target_dir: Path, required_bytes: int = 0, min_reserve_bytes: int = 24 * 1024 * 1024, label: str = "storage") -> None:
    """Verify disk headroom before writing uploads or extracted evidence."""
    probe = target_dir if target_dir.exists() else target_dir.parent
    usage = shutil.disk_usage(str(probe))
    needed = max(0, int(required_bytes)) + max(0, int(min_reserve_bytes))
    if usage.free < needed:
        free_mb = usage.free / (1024.0 * 1024.0)
        need_mb = needed / (1024.0 * 1024.0)
        raise InsufficientStorageError(
            f"Insufficient {label} disk space ({free_mb:.1f} MB free, need at least {need_mb:.1f} MB including safety headroom)."
        )


def get_storage_diagnostics(runtime_dir: Path, temp_dir: Path | None = None) -> dict[str, Any]:
    """Return safe, path-free disk & storage usage diagnostics."""
    persistent = _fs_stats(runtime_dir)
    ephemeral_root = Path(tempfile.gettempdir())
    ephemeral = _fs_stats(ephemeral_root)
    tmp_b, tmp_c = _temp_video_stats(temp_dir)

    categories = {}
    for key, sub in (
        ("video_cases", runtime_dir / "multimodal" / "video"),
        ("audio_cases", runtime_dir / "multimodal" / "audio"),
        ("attribution_cases", runtime_dir / "multimodal" / "attribution"),
        ("image_uploads", runtime_dir / "uploads"),
        ("reports", runtime_dir / "reports"),
        ("runtime_temp", runtime_dir / "temp"),
    ):
        b, c = _dir_stats(sub)
        categories[key] = {"size_mb": round(b / (1024.0 * 1024.0), 2), "file_count": c}

    # DB + WAL size
    db_bytes = 0
    db_count = 0
    for suffix in ("truepixel.db", "truepixel.db-wal", "truepixel.db-shm"):
        p = runtime_dir / suffix
        if p.exists():
            try:
                db_bytes += p.stat().st_size
                db_count += 1
            except OSError:
                pass
    categories["database"] = {"size_mb": round(db_bytes / (1024.0 * 1024.0), 2), "file_count": db_count}

    free_mb = persistent["free_mb"]
    total_mb = persistent["total_mb"]
    used_pct = persistent["used_pct"]
    warning = free_mb < 64.0 or (total_mb <= 2048.0 and used_pct >= 85.0)
    critical = free_mb < 20.0 or (total_mb <= 2048.0 and used_pct >= 95.0)

    # Also compute total raw video bytes lingering in persistent video_cases (candidates for safe reclamation)
    raw_vid_bytes = 0
    raw_vid_count = 0
    vroot = runtime_dir / "multimodal" / "video"
    if vroot.exists():
        for root, _dirs, files in os.walk(vroot):
            for fname in files:
                if Path(fname).suffix.lower() in VIDEO_RAW_EXTS and fname.startswith("source."):
                    try:
                        raw_vid_bytes += os.path.getsize(os.path.join(root, fname))
                        raw_vid_count += 1
                    except OSError:
                        pass

    return {
        "total_mb": persistent["total_mb"],
        "used_mb": persistent["used_mb"],
        "free_mb": free_mb,
        "used_pct": used_pct,
        "inodes_total": persistent.get("inodes_total"),
        "inodes_free": persistent.get("inodes_free"),
        "temp_fs_total_mb": ephemeral["total_mb"],
        "temp_fs_free_mb": ephemeral["free_mb"],
        "temp_fs_used_pct": ephemeral["used_pct"],
        "temp_video_mb": round(tmp_b / (1024.0 * 1024.0), 2),
        "temp_video_files": tmp_c,
        "reclaimable_raw_videos_mb": round(raw_vid_bytes / (1024.0 * 1024.0), 2),
        "reclaimable_raw_videos_count": raw_vid_count,
        "warning": warning,
        "critical": critical,
        "warning_message": (
            f"CRITICAL: persistent storage at {used_pct:.1f}% ({free_mb:.1f} MB free)."
            if critical
            else (f"LOW STORAGE: persistent volume at {used_pct:.1f}% ({free_mb:.1f} MB free)." if warning else None)
        ),
        "categories": categories,
    }


def cleanup_stale_temp_dirs(extra_temp_dir: Path | None = None, max_age_sec: int = 3600) -> dict[str, Any]:
    """Delete expired `tpx_vid_*`, `tpx_aud_*`, and `tpx_ort_sub_*` temp directories."""
    cutoff = time.time() - max(0, int(max_age_sec))
    removed = 0
    reclaimed_bytes = 0
    roots = {Path(tempfile.gettempdir())}
    if extra_temp_dir is not None:
        roots.add(extra_temp_dir)
    for root in roots:
        if not root.exists():
            continue
        try:
            for entry in list(root.iterdir()):
                if not entry.name.startswith(TEMP_DIR_PREFIXES):
                    continue
                try:
                    if entry.stat().st_mtime > cutoff:
                        continue
                    if entry.is_dir():
                        b, _c = _dir_stats(entry)
                        shutil.rmtree(entry, ignore_errors=True)
                        reclaimed_bytes += b
                        removed += 1
                    elif entry.is_file():
                        b = entry.stat().st_size
                        entry.unlink(missing_ok=True)
                        reclaimed_bytes += b
                        removed += 1
                except OSError:
                    continue
        except OSError:
            continue
    return {"removed_entries": removed, "reclaimed_mb": round(reclaimed_bytes / (1024.0 * 1024.0), 2)}


def reclaim_raw_video_sources(
    runtime_dir: Path,
    valid_db_ids: set[str] | None = None,
    remove_orphans: bool = True,
    max_temp_age_sec: int = 3600,
) -> dict[str, Any]:
    """
    Safely reclaim disk space on the persistent volume WITHOUT deleting:
      - SQLite database records / investigation history
      - Generated PDF / JSON forensic reports
      - Small extracted frame thumbnails (frames/frame_*.jpg)
    Removes ONLY:
      1. Archived large raw `source.{mp4,mov,avi,mkv,webm}` files inside `multimodal/video/VID-*`
      2. Orphan/empty `multimodal/video/VID-*` folders not present in DB (when `valid_db_ids` given)
      3. Expired temp directories (`tpx_vid_*`, `tpx_aud_*`, `tpx_ort_sub_*`)
    """
    before = get_storage_diagnostics(runtime_dir, runtime_dir / "temp")
    removed_files = 0
    removed_orphan_dirs = 0
    reclaimed_bytes = 0

    vroot = runtime_dir / "multimodal" / "video"
    if vroot.exists():
        for case_dir in list(vroot.iterdir()):
            if not case_dir.is_dir():
                continue
            # Clean orphan dir only if explicitly NOT referenced in DB
            if remove_orphans and valid_db_ids is not None and case_dir.name not in valid_db_ids:
                b, _c = _dir_stats(case_dir)
                shutil.rmtree(case_dir, ignore_errors=True)
                reclaimed_bytes += b
                removed_orphan_dirs += 1
                continue
            # Otherwise remove ONLY the large raw source video blob; keep frames/thumbnails!
            for child in list(case_dir.iterdir()):
                if child.is_file() and child.name.startswith("source.") and child.suffix.lower() in VIDEO_RAW_EXTS:
                    try:
                        b = child.stat().st_size
                        child.unlink(missing_ok=True)
                        reclaimed_bytes += b
                        removed_files += 1
                    except OSError:
                        continue

    temp_res = cleanup_stale_temp_dirs(runtime_dir / "temp", max_age_sec=max_temp_age_sec)
    after = get_storage_diagnostics(runtime_dir, runtime_dir / "temp")
    return {
        "removed_raw_video_files": removed_files,
        "removed_orphan_dirs": removed_orphan_dirs,
        "stale_temp_cleanup": temp_res,
        "reclaimed_raw_mb": round(reclaimed_bytes / (1024.0 * 1024.0), 2),
        "before": {"used_mb": before["used_mb"], "free_mb": before["free_mb"], "used_pct": before["used_pct"]},
        "after": {"used_mb": after["used_mb"], "free_mb": after["free_mb"], "used_pct": after["used_pct"]},
    }


def make_temp_upload_dir(prefix: str = "tpx_vid_", preferred_root: Path | None = None) -> Path:
    """Create a unique per-request temp dir on ephemeral disk (OS tmpdir) with free-space verification."""
    root = preferred_root if (preferred_root is not None and preferred_root.exists()) else Path(tempfile.gettempdir())
    ensure_free_space(root, required_bytes=0, min_reserve_bytes=32 * 1024 * 1024, label="temporary upload")
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(root)))


async def stream_upload_to_tempfile(
    upload_file: Any,
    dest_path: Path,
    max_bytes: int,
    min_reserve_bytes: int = 32 * 1024 * 1024,
) -> tuple[int, str]:
    """
    Stream FastAPI UploadFile in 1 MiB chunks directly to `dest_path`, computing SHA-256 incrementally.
    Raises PayloadTooLargeError (HTTP 413) or InsufficientStorageError (HTTP 507) immediately without
    buffering the whole file in RAM. Caller owns deleting dest_path's temp dir in `finally`.
    """
    ensure_free_space(dest_path.parent, required_bytes=0, min_reserve_bytes=min_reserve_bytes, label="temporary upload")
    h = hashlib.sha256()
    total = 0
    try:
        with dest_path.open("wb") as out:
            while True:
                chunk = await upload_file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise PayloadTooLargeError(
                        f"Upload exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
                    )
                if total % (16 * UPLOAD_CHUNK_BYTES) < len(chunk):
                    ensure_free_space(dest_path.parent, required_bytes=UPLOAD_CHUNK_BYTES, min_reserve_bytes=min_reserve_bytes, label="temporary upload")
                h.update(chunk)
                out.write(chunk)
    except OSError as exc:
        if getattr(exc, "errno", None) == 28:
            raise InsufficientStorageError("Server temporary disk ran out of space while receiving the upload.") from exc
        raise
    return total, h.hexdigest()
