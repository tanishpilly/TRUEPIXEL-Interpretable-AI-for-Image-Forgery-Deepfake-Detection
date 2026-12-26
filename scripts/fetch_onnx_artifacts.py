"""
TRUEPIXEL — Pinned ONNX Artifact Fetcher & SHA-256 Verifier.

Guarantees supply-chain integrity for Docker builds and deployments:
  - Enforces exact byte-size and SHA-256 verification against backend/models/onnx_manifest.json.
  - Fails loudly (exit code 1) if ANY required artifact is missing, truncated, or corrupted.
  - Uses atomic .part downloads and deletes corrupted files immediately.
  - NEVER silently downloads unverified weights from unpinned URLs.

Usage:
  # Verify already-staged ONNX directory + bundled AASIST/YuNet helpers:
  python scripts/fetch_onnx_artifacts.py --verify-only --onnx-dir /app/models/onnx

  # Download from a pinned release asset base URL (e.g. GitHub Release or HF commit SHA):
  python scripts/fetch_onnx_artifacts.py --base-url https://github.com/.../releases/download/truepixel-onnx-fp32-v1 --onnx-dir /app/models/onnx

  # Verify/copy from a mounted local cache directory:
  python scripts/fetch_onnx_artifacts.py --source-dir /cache/onnx --onnx-dir /app/models/onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = PROJECT_ROOT / "backend" / "models" / "onnx_manifest.json"
CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(CHUNK_SIZE)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> tuple[bool, str]:
    if not path.exists():
        return False, f"missing ({path})"
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        return False, f"size mismatch (got {actual_bytes}, expected {expected_bytes})"
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha256.lower():
        return False, f"sha256 mismatch (got {actual_sha}, expected {expected_sha256.lower()})"
    return True, f"ok ({actual_bytes} bytes, sha256={actual_sha[:12]}...)"


def download_verified(url: str, dest: Path, expected_bytes: int, expected_sha256: str, timeout: int = 180) -> None:
    if not url.startswith(("https://",)):
        raise ValueError(f"Refusing non-HTTPS artifact URL: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TRUEPIXEL-Artifact-Verifier/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out, length=CHUNK_SIZE)
        ok, msg = verify_file(part, expected_bytes, expected_sha256)
        if not ok:
            raise RuntimeError(f"Downloaded artifact failed integrity check for {dest.name}: {msg}")
        part.replace(dest)
    except Exception:
        if part.exists():
            part.unlink()
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch and SHA-256 verify TRUEPIXEL ONNX artifacts.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--onnx-dir", type=Path, required=True, help="Target directory for FP32 ONNX artifacts.")
    ap.add_argument("--source-dir", type=Path, default=None, help="Optional local cache directory to copy from.")
    ap.add_argument("--base-url", type=str, default=os.getenv("TRUEPIXEL_ARTIFACT_BASE_URL", ""), help="Pinned HTTPS base URL (GitHub Release or HF commit SHA).")
    ap.add_argument("--verify-only", action="store_true", help="Never download or copy; fail if any artifact is missing or invalid.")
    ap.add_argument("--skip-helpers", action="store_true", help="Skip verifying bundled AASIST/YuNet helpers.")
    ap.add_argument("--report-out", type=Path, default=None, help="Optional JSON report path.")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not manifest.get("policy", {}).get("sha256_required", True):
        print("[FAIL] Refusing manifest with sha256_required=false", file=sys.stderr)
        return 1

    args.onnx_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failed = False

    print(f"Manifest: {args.manifest} (bundle={manifest['artifact_bundle_tag']})")
    for art in manifest["artifacts"]:
        dest = args.onnx_dir / art["filename"]
        exp_bytes = int(art["bytes"])
        exp_sha = str(art["sha256"]).lower()
        action = "verify_existing"

        ok, msg = verify_file(dest, exp_bytes, exp_sha)
        if not ok and not args.verify_only:
            if args.source_dir is not None:
                src = args.source_dir / art["filename"]
                if src.exists():
                    action = "copy_from_source_dir"
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    shutil.copy2(src, tmp)
                    ok_s, msg_s = verify_file(tmp, exp_bytes, exp_sha)
                    if ok_s:
                        tmp.replace(dest)
                        ok, msg = True, msg_s
                    else:
                        tmp.unlink(missing_ok=True)
                        msg = f"source copy failed: {msg_s}"
            elif art.get("pinned_url"):
                url = str(art["pinned_url"])
                action = f"download:{url}"
                try:
                    download_verified(url, dest, exp_bytes, exp_sha)
                    ok, msg = verify_file(dest, exp_bytes, exp_sha)
                except Exception as exc:
                    ok, msg = False, str(exc)
            elif args.base_url:
                base = args.base_url.rstrip("/")
                url = f"{base}/{art['release_asset_name']}"
                action = f"download:{url}"
                try:
                    download_verified(url, dest, exp_bytes, exp_sha)
                    ok, msg = verify_file(dest, exp_bytes, exp_sha)
                except Exception as exc:
                    ok, msg = False, str(exc)
            else:
                msg = f"{msg} — no --base-url / TRUEPIXEL_ARTIFACT_BASE_URL or --source-dir provided (refusing unverified fetch)"

        print(f"[{'PASS' if ok else 'FAIL'}] {art['filename']:34s} | {art['license']:<20s} | {msg}")
        results.append({
            "id": art["id"],
            "filename": art["filename"],
            "ok": ok,
            "bytes": exp_bytes,
            "sha256": exp_sha,
            "license": art["license"],
            "upstream_source": art["upstream_source"],
            "action": action,
            "detail": msg,
        })
        if not ok and art.get("required", True):
            failed = True

    if not args.skip_helpers:
        for helper in manifest.get("bundled_helper_artifacts", []):
            hpath = PROJECT_ROOT / helper["path"]
            ok, msg = verify_file(hpath, int(helper["bytes"]), str(helper["sha256"]).lower())
            print(f"[{'PASS' if ok else 'FAIL'}] {helper['path']:34s} | {helper['license']:<20s} | {msg}")
            results.append({
                "id": helper["id"],
                "path": helper["path"],
                "ok": ok,
                "bytes": int(helper["bytes"]),
                "sha256": str(helper["sha256"]).lower(),
                "license": helper["license"],
                "upstream_source": helper["upstream_source"],
                "action": "verify_bundled",
                "detail": msg,
            })
            if not ok and helper.get("required", True):
                failed = True

    report = {
        "bundle_tag": manifest["artifact_bundle_tag"],
        "verified": not failed,
        "total_items": len(results),
        "passed_items": sum(1 for r in results if r["ok"]),
        "total_onnx_bytes": sum(int(a["bytes"]) for a in manifest["artifacts"]),
        "results": results,
    }
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if failed:
        print(f"\n[ERROR] Artifact verification FAILED ({report['passed_items']}/{report['total_items']} passed). Aborting.", file=sys.stderr)
        return 1

    print(f"\n[OK] All {report['total_items']}/{report['total_items']} artifacts verified ({report['total_onnx_bytes'] / (1024*1024):.2f} MiB FP32 ONNX).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
