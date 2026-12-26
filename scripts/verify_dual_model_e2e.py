#!/usr/bin/env python3
"""Live dual-model E2E verification script (CASIA 2.0 + CIFAKE 32x32)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    os.chdir(ROOT)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8022"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = "http://127.0.0.1:8022"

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
        assert ready, "Server failed to start"
        assert h["forgery_model_loaded"] is True and h["ai_generated_model_loaded"] is True
        print("[PASS] /api/health: BOTH independent models loaded:", h)

        ms = get_json("/api/models/status")
        assert ms["forgery_detector"]["loaded"] and ms["ai_generated_detector"]["loaded"]
        print("[PASS] /api/models/status: CASIA=", ms["forgery_detector"]["model_version"], "| CIFAKE=", ms["ai_generated_detector"]["model_version"])

        ds = get_json("/api/datasets/status")
        assert ds["cifake_inspection"]["crc_passed"] is True
        assert ds["cifake_metrics"]["test_metrics"]["accuracy"] == 0.9435
        print("[PASS] /api/datasets/status: cifake_test_acc=0.9435 | casia_loc_iou=", ds["localization_audit"]["mean_iou"])

        # Real CIFAKE 32x32 AI-generated sample
        inv_ai = post_json("/api/analyze/sample", {"sample_id": "cifake_fake_1"})
        d_ai = {d["detector_name"]: d for d in inv_ai["detectors"]}
        assert d_ai["ai_generated_detector"]["status"] == "completed"
        print(
            "[PASS] /api/analyze/sample (cifake_fake_1 32x32):",
            "verdict=", inv_ai["final_verdict"],
            "| CIFAKE=", d_ai["ai_generated_detector"]["predicted_label"], d_ai["ai_generated_detector"]["score"],
            "| CASIA=", d_ai["forgery_detector"]["predicted_label"], d_ai["forgery_detector"]["score"],
        )

        # Real CASIA tampered high-res sample
        inv_tp = post_json("/api/analyze/sample", {"sample_id": "tp_1"})
        d_tp = {d["detector_name"]: d for d in inv_tp["detectors"]}
        flags = [f["code"] for f in inv_tp["uncertainty"]["flags"]]
        assert "cifake_resolution_mismatch" in flags
        print(
            "[PASS] /api/analyze/sample (tp_1 high-res):",
            "verdict=", inv_tp["final_verdict"],
            "| CASIA=", d_tp["forgery_detector"]["score"],
            "| CIFAKE=", d_tp["ai_generated_detector"]["score"],
            "| flags=", flags,
        )

        # Invalid image rejection check
        boundary = "----TPXBoundary7"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="bad.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
            "NOT_AN_IMAGE\r\n"
            f"--{boundary}--\r\n"
        ).encode()
        req = urllib.request.Request(
            base + "/api/analyze/ai-generated",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=15)
            raise AssertionError("Expected HTTP 400 on invalid image")
        except urllib.error.HTTPError as e:
            assert e.code == 400
        print("[PASS] /api/analyze/ai-generated rejects invalid image bytes (HTTP 400)")

        # Export updated dual-model PDF dossier
        inv_id = inv_tp["id"]
        post_json(f"/api/report/{inv_id}/export?format=pdf", {})
        pdf_p = ROOT / "runtime" / "reports" / f"{inv_id}_forensic_report.pdf"
        assert pdf_p.exists() and pdf_p.read_bytes()[:4] == b"%PDF"
        print(f"[PASS] Dual-model PDF exported: {pdf_p.name} ({pdf_p.stat().st_size:,} bytes, valid %PDF)")

        print("\n=== ALL LIVE DUAL-MODEL E2E CHECKS PASSED! ===")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
