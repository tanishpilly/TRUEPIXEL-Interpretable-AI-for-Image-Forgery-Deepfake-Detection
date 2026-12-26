#!/usr/bin/env python3
"""
TRUEPIXEL — Phase 7 & 9: Controlled 10-Case Regression Test Suite (A–J).
Tests real untouched demo samples, real user uploads (WhatsApp, PNG, poster),
and invalid bytes through the fixed live FastAPI inference pipeline.
Saves TRUEPIXEL_REGRESSION_RESULTS.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent


def multipart(field: str, filename: str, content: bytes, ctype: str):
    b = "----TPXRegress42"
    body = (
        f"--{b}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + content + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def main() -> int:
    os.chdir(ROOT)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8028"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = "http://127.0.0.1:8028"

    def get_json(p: str):
        with urllib.request.urlopen(base + p, timeout=30) as r:
            return json.loads(r.read().decode())

    def post_json(p: str, body: dict):
        req = urllib.request.Request(base + p, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.loads(r.read().decode())

    def upload(p: str, fp: Path, ctype: str):
        body, hdr = multipart("file", fp.name, fp.read_bytes(), ctype)
        req = urllib.request.Request(base + p, data=body, headers={"Content-Type": hdr}, method="POST")
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.loads(r.read().decode())

    cases = [
        ("A_casia_authentic", ROOT / "runtime/demo_samples/A_casia_authentic.jpg", "image/jpeg"),
        ("B_casia_splicing", ROOT / "runtime/demo_samples/B_casia_splicing.png", "image/png"),
        ("C_casia_copymove", ROOT / "runtime/demo_samples/C_casia_copymove.png", "image/png"),
        ("D_cifake_real", ROOT / "runtime/demo_samples/D_cifake_real.jpg", "image/jpeg"),
        ("E_cifake_fake", ROOT / "runtime/demo_samples/E_cifake_fake.jpg", "image/jpeg"),
        ("F_casia_ambiguous", ROOT / "runtime/demo_samples/F_casia_ambiguous.jpg", "image/jpeg"),
        ("G_user_highres_png", ROOT / "runtime/uploads/TPX-06CAD41323/original.png", "image/png"),
        ("H_user_poster_jpeg", ROOT / "runtime/uploads/TPX-9D97F54E62/original.jpeg", "image/jpeg"),
        ("I_user_whatsapp_jpeg", ROOT / "runtime/uploads/TPX-756800B871/original.jpeg", "image/jpeg"),
    ]

    try:
        ready = False
        for _ in range(50):
            try:
                get_json("/api/health")
                ready = True
                break
            except Exception:
                time.sleep(0.5)
        assert ready, "Server failed to start"

        results = []
        last_pdf_inv = None
        for key, fp, ct in cases:
            inv = upload("/api/analyze", fp, ct)
            d = {x["detector_name"]: x for x in inv["detectors"]}
            fd = d["forgery_detector"]
            ad = d["ai_generated_detector"]
            sb = inv["fusion"].get("score_breakdown", {})
            rec = {
                "case": key,
                "investigation_id": inv["id"],
                "filename": inv["filename"],
                "dimensions": f"{inv['width']}x{inv['height']}",
                "format": inv["image_format"],
                "casia_raw_prob": (fd["probabilities"] or {}).get("raw_tampered"),
                "casia_cal_prob": fd["score"],
                "casia_domain": sb.get("casia_domain_status"),
                "cifake_raw_prob": (ad["probabilities"] or {}).get("raw_ai_generated"),
                "cifake_cal_prob": ad["score"],
                "cifake_domain": sb.get("cifake_domain_status"),
                "pixel_dna_residual_score": sb.get("pixel_dna_residual_score"),
                "copy_move_score": sb.get("copy_move_score"),
                "final_verdict": inv["final_verdict"],
                "uncertainty_level": inv["uncertainty"]["level"],
                "flags": [f["code"] for f in inv["uncertainty"]["flags"]],
                "reasoning": inv["verdict_summary"],
            }
            results.append(rec)
            print(f"[{key:20s}] verdict={rec['final_verdict']:18s} | casia={rec['casia_cal_prob']:.3f}({rec['casia_domain']}) | cifake={rec['cifake_cal_prob']:.3f}({rec['cifake_domain']}) | flags={rec['flags']}")
            print(f"    reason: {rec['reasoning']}")
            if key == "I_user_whatsapp_jpeg":
                last_pdf_inv = inv

        # Verify key regression assertions!
        by_k = {r["case"]: r for r in results}
        assert by_k["A_casia_authentic"]["final_verdict"] == "Likely authentic"
        assert by_k["B_casia_splicing"]["final_verdict"] == "Likely manipulated"
        assert by_k["C_casia_copymove"]["final_verdict"] == "Likely manipulated"
        assert by_k["D_cifake_real"]["final_verdict"] == "Likely authentic", f"Expected D_cifake_real to be Likely authentic, got {by_k['D_cifake_real']['final_verdict']}"
        assert by_k["E_cifake_fake"]["final_verdict"] == "Likely AI-generated"
        assert by_k["F_casia_ambiguous"]["final_verdict"] == "Inconclusive"
        assert "Insufficient" not in by_k["I_user_whatsapp_jpeg"]["reasoning"] and "insufficient" not in by_k["I_user_whatsapp_jpeg"]["reasoning"].lower()
        assert "casia_aspect_ratio_shift" in by_k["I_user_whatsapp_jpeg"]["flags"]
        assert "if available" not in json.dumps(results)

        # Case J: Invalid image upload
        bad_body, bad_hdr = multipart("file", "corrupt.jpg", b"CORRUPT_NOT_JPEG", "image/jpeg")
        req = urllib.request.Request(base + "/api/analyze", data=bad_body, headers={"Content-Type": bad_hdr}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=15)
            raise AssertionError("Expected HTTP 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
            case_j = {"case": "J_invalid_image", "http_status": e.code, "passed": True}
        print("[J_invalid_image     ] HTTP 400 rejected cleanly")

        # Verify fresh PDF on WhatsApp image includes domain statuses + both versions + specific reasoning
        wid = last_pdf_inv["id"]
        post_json(f"/api/report/{wid}/export?format=pdf", {})
        pdf_p = ROOT / "runtime/reports" / f"{wid}_forensic_report.pdf"
        txt = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(pdf_p)).pages)
        assert "out_of_domain_downscaled" in txt and "aspect_ratio_shift" in txt
        print(f"[PASS] PDF verified with explicit domain statuses: {pdf_p.name}")

        out = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "cases": results,
            "invalid_upload_case": case_j,
            "pdf_verified": str(pdf_p),
        }
        (ROOT / "TRUEPIXEL_REGRESSION_RESULTS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("\n=== ALL 10 CONTROLLED REGRESSION CASES (A–J) PASSED! ===")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
