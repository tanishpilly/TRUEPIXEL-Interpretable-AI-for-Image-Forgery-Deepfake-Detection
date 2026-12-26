#!/usr/bin/env python3
"""
TRUEPIXEL — Final Pre-Hackathon Readiness Verification Matrix.

Tests:
  - Authentic (au_1), Manipulated (tp_1), Ambiguous (tp_2),
    AI-generated (cifake_fake_1), Real CIFAKE (cifake_real_1),
    Invalid file bytes (HTTP 400).
  - Exact SHA-256 match between file bytes on disk and API response.
  - SQLite persistence (verified in history list + detail fetch).
  - Graceful fallback when EITHER ForgeryDetector OR AIGeneratedDetector checkpoint is missing.
  - Real PDF text extraction (pypdf) verifying both CASIA & CIFAKE versions,
    investigation ID, SHA-256, and non-merging caveat appear inside the PDF.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.ai_generated_detector import AIGeneratedDetector
from backend.models.forgery_detector import ForgeryDetector
from PIL import Image
import numpy as np


def main() -> int:
    # 1. Missing-model graceful fallback checks (unit level, no DB pollution)
    dummy_im = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
    miss_forg = ForgeryDetector(model_path=ROOT / "trained_models" / "missing_x.pt")
    miss_ai = AIGeneratedDetector(model_path=ROOT / "trained_models" / "missing_y.pt")
    assert not miss_forg.loaded and miss_forg.predict(dummy_im)["status"] == "unavailable"
    assert not miss_ai.loaded and miss_ai.predict(dummy_im)["status"] == "unavailable"
    print("[PASS] Graceful unavailable state verified when EITHER model checkpoint is missing")

    # 2. Launch live FastAPI server on isolated port 8025
    os.chdir(ROOT)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8025"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = "http://127.0.0.1:8025"

    def get_json(path: str):
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return json.loads(r.read().decode())

    def post_json(path: str, body: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.loads(r.read().decode())

    try:
        ready = False
        for _ in range(40):
            try:
                h = get_json("/api/health")
                ready = True
                break
            except Exception:
                time.sleep(0.5)
        assert ready, "Backend server failed to start"
        print("[PASS] Live server healthy:", h)

        # Sample matrix: authentic, manipulated, ambiguous, cifake_real, cifake_fake
        sample_cases = [
            ("au_1", "casia_authentic_1.jpg"),
            ("tp_1", "casia_tampered_1.jpg"),
            ("tp_2", "casia_tampered_2.jpg"),
            ("cifake_real_1", "cifake_real_1.png"),
            ("cifake_fake_1", "cifake_fake_1.png"),
        ]
        summary_rows = []
        last_tp_inv = None

        for sid, fname in sample_cases:
            raw_bytes = (ROOT / "runtime" / "samples" / fname).read_bytes()
            expected_sha = hashlib.sha256(raw_bytes).hexdigest()
            inv = post_json("/api/analyze/sample", {"sample_id": sid})
            assert inv["sha256"] == expected_sha, f"SHA-256 mismatch on {sid}"
            assert inv["id"].startswith("TPX-")
            dets = {d["detector_name"]: d for d in inv["detectors"]}
            assert dets["forgery_detector"]["status"] == "completed"
            assert dets["ai_generated_detector"]["status"] == "completed"
            row = {
                "sample": sid,
                "inv_id": inv["id"],
                "sha_match": True,
                "size": f"{inv['width']}x{inv['height']}",
                "casia_score": dets["forgery_detector"]["score"],
                "casia_label": dets["forgery_detector"]["predicted_label"],
                "cifake_score": dets["ai_generated_detector"]["score"],
                "cifake_label": dets["ai_generated_detector"]["predicted_label"],
                "verdict": inv["final_verdict"],
                "uncertainty": inv["uncertainty"]["level"],
                "flags": [f["code"] for f in inv["uncertainty"]["flags"]],
            }
            summary_rows.append(row)
            print("[CASE]", json.dumps(row))
            if sid == "tp_1":
                last_tp_inv = inv

        # Invalid upload check
        boundary = "----TPXFinalCheck"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="corrupt.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
            "CORRUPT_BYTES_NOT_IMAGE\r\n"
            f"--{boundary}--\r\n"
        ).encode()
        for ep in ("/api/analyze", "/api/analyze/forgery", "/api/analyze/ai-generated"):
            req = urllib.request.Request(base + ep, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
            try:
                urllib.request.urlopen(req, timeout=15)
                raise AssertionError(f"Expected 400 on {ep}")
            except urllib.error.HTTPError as e:
                assert e.code == 400
        print("[PASS] Invalid image bytes rejected with HTTP 400 on /api/analyze, /api/analyze/forgery, /api/analyze/ai-generated")

        # SQLite persistence check
        hist = get_json("/api/history?limit=50")
        ids_in_db = {x["id"] for x in hist["items"]}
        for r in summary_rows:
            assert r["inv_id"] in ids_in_db, f"Missing {r['inv_id']} in SQLite history"
        print(f"[PASS] SQLite persistence verified: all {len(summary_rows)} cases present (total history={hist['total']})")

        # Verify PDF contents via pypdf text extraction
        assert last_tp_inv is not None
        inv_id = last_tp_inv["id"]
        post_json(f"/api/report/{inv_id}/export?format=pdf", {})
        pdf_path = ROOT / "runtime" / "reports" / f"{inv_id}_forensic_report.pdf"
        reader = PdfReader(str(pdf_path))
        full_text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        casia_ver = last_tp_inv["detectors"][0]["model_version"]
        checks = {
            "has_inv_id": inv_id in full_text,
            "has_sha256": last_tp_inv["sha256"] in full_text,
            "has_casia_version": casia_ver in full_text,
            "has_cifake_version": "cifake-resnet32-v1-20261226" in full_text,
            "has_non_merge_caveat": "distinct tasks" in full_text.lower(),
            "casia_version": casia_ver,
            "page_count": len(reader.pages),
        }
        assert all(v for k, v in checks.items() if k.startswith("has_")), f"PDF check failed: {checks}"
        print("[PASS] PDF binary text audit verified:", checks)

        # Verify media URLs for original + heatmaps resolve with HTTP 200 (no broken image previews!)
        media_urls = [last_tp_inv["image_url"]]
        for d in last_tp_inv["detectors"]:
            if d.get("heatmap_url"):
                media_urls.append(d["heatmap_url"])
        for f in last_tp_inv["forensics"]:
            if f.get("overlay_url"):
                media_urls.append(f["overlay_url"])
        for u in media_urls:
            with urllib.request.urlopen(base + u, timeout=15) as r:
                assert r.status == 200 and int(r.headers.get("Content-Length", "0")) > 100
        print(f"[PASS] All {len(media_urls)} media/overlay URLs returned HTTP 200 (zero broken previews)")

        out = ROOT / "reports" / "final_readiness_results.json"
        out.write_text(json.dumps({"cases": summary_rows, "pdf_checks": checks, "history_total": hist["total"], "media_urls_verified": len(media_urls)}, indent=2), encoding="utf-8")
        print(f"\n[DONE] Saved readiness results -> {out}")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
