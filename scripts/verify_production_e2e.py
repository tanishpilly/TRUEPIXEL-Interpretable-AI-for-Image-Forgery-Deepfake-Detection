#!/usr/bin/env python3
"""
TRUEPIXEL — Full Live Production E2E Verification
Tests the ACTUAL deployed Railway backend (https://truepixel-backend-production.up.railway.app)
with Origin: https://truepixel-seven.vercel.app across all required endpoints and image classes.
"""

from __future__ import annotations

import json
import mimetypes
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://truepixel-backend-production.up.railway.app"
ORIGIN = "https://truepixel-seven.vercel.app"


def get_json(path: str) -> tuple[int, dict, dict]:
    req = urllib.request.Request(f"{API}{path}", headers={"Origin": ORIGIN})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, dict(r.headers), json.loads(r.read().decode("utf-8"))


def post_multipart(path: str, filename: str, raw: bytes) -> tuple[int, dict]:
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + raw + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{API}{path}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Origin": ORIGIN},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8", errors="replace") or "{}")


def main() -> int:
    results = {"backend_url": API, "frontend_origin": ORIGIN, "checks": []}

    # 1. Health + CORS
    st, hdrs, health = get_json("/api/health")
    acao = hdrs.get("access-control-allow-origin") or hdrs.get("Access-Control-Allow-Origin")
    assert st == 200 and health["status"] == "ok"
    assert health["commfor_model_loaded"] and health["forgery_model_loaded"] and health["ai_generated_model_loaded"]
    assert acao == ORIGIN, f"CORS mismatch: {acao}"
    print(f"[PASS] GET /api/health -> HTTP {st} | CORS={acao} | all 3 models loaded", flush=True)
    results["health"] = health
    results["cors_allow_origin"] = acao

    # 2. Models status
    st, _, ms = get_json("/api/models/status")
    assert st == 200 and len(ms["models"]) == 3 and all(m["loaded"] for m in ms["models"])
    print(f"[PASS] GET /api/models/status -> {[(m['detector_name'], m['model_version']) for m in ms['models']]}", flush=True)

    # 3. Demo samples manifest + sample image HTTP 200
    st, _, smp = get_json("/api/samples")
    assert st == 200 and len(smp["samples"]) >= 1
    first_img_url = smp["samples"][0]["image_url"]
    with urllib.request.urlopen(f"{API}{first_img_url}", timeout=20) as r:
        assert r.status == 200 and "image/" in (r.headers.get("Content-Type") or "")
    print(f"[PASS] GET /api/samples -> {len(smp['samples'])} samples | {first_img_url} HTTP 200", flush=True)
    results["demo_sample_count"] = len(smp["samples"])

    # 4. Full POST /api/analyze matrix
    cases = [
        ("Real photo (CASIA Au)", "A_casia_authentic.jpg", (ROOT / "runtime/demo_samples/A_casia_authentic.jpg").read_bytes(), "REAL IMAGE"),
        ("AI-generated (hi-res PNG)", "test1.png", (ROOT / "runtime/uploads/TPX-06CAD41323/original.png").read_bytes(), "AI-GENERATED IMAGE"),
        ("AI-generated (32x32 CIFAKE)", "E_cifake_fake.jpg", (ROOT / "runtime/demo_samples/E_cifake_fake.jpg").read_bytes(), "AI-GENERATED IMAGE"),
        ("Manipulated real (CASIA Tp_D)", "B_casia_splicing.png", (ROOT / "runtime/demo_samples/B_casia_splicing.png").read_bytes(), "REAL IMAGE"),
        ("Inconclusive (poster)", "dbms_poster.jpeg", (ROOT / "runtime/uploads/TPX-9D97F54E62/original.jpeg").read_bytes(), "INCONCLUSIVE"),
    ]
    created_ids = []
    for name, fname, raw, expected in cases:
        st, d = post_multipart("/api/analyze", fname, raw)
        assert st == 200, f"{name}: HTTP {st} {d}"
        created_ids.append(d["id"])
        sb = (d.get("fusion") or {}).get("score_breakdown") or {}
        mf = (d.get("fusion") or {}).get("manipulation_finding") or {}
        verdict = d.get("final_verdict")
        assert verdict == expected, f"{name}: expected {expected}, got {verdict}"
        if "Manipulated" in name:
            assert mf.get("status") == "tampered", f"Expected separate manipulation=tampered, got {mf}"
        print(f"[PASS] {name:30s} -> {verdict:18s} | AI={sb.get('primary_ai_score')} (raw={sb.get('primary_ai_raw_score')}, {sb.get('primary_ai_detector')}) | manip={mf.get('status')}({mf.get('score')})", flush=True)
        results["checks"].append({
            "case": name,
            "id": d["id"],
            "verdict": verdict,
            "primary_ai_detector": sb.get("primary_ai_detector"),
            "primary_ai_score": sb.get("primary_ai_score"),
            "primary_ai_raw_score": sb.get("primary_ai_raw_score"),
            "manipulation_status": mf.get("status"),
            "casia_score": mf.get("score"),
            "sha256_prefix": d["sha256"][:16],
        })

    # Verify uploaded preview media returns HTTP 200
    st0, _, inv0 = get_json(f"/api/history/{created_ids[0]}")
    with urllib.request.urlopen(f"{API}{inv0['image_url']}", timeout=20) as r:
        assert r.status == 200 and len(r.read()) > 1000
    print(f"[PASS] GET /media/... preview -> HTTP 200 ({inv0['image_url']})", flush=True)

    # 5. Invalid upload -> HTTP 400
    st_bad, bad_d = post_multipart("/api/analyze", "invalid.jpg", b"not-an-image-bytes")
    assert st_bad == 400
    print(f"[PASS] Invalid upload rejected -> HTTP {st_bad} ({bad_d.get('detail')})", flush=True)

    # 6. History persistence
    st, _, hist = get_json("/api/history")
    assert st == 200 and hist["total"] >= len(created_ids)
    print(f"[PASS] GET /api/history -> {hist['total']} persisted investigation(s) on /data/runtime", flush=True)

    # 7. PDF export & download
    inv_id = created_ids[3]  # B_casia_splicing.png (shows both REAL IMAGE + CASIA tampered + Grad-CAM!)
    req_exp = urllib.request.Request(f"{API}/api/report/{inv_id}/export?format=pdf", method="POST", headers={"Origin": ORIGIN})
    with urllib.request.urlopen(req_exp, timeout=30) as r:
        exp_meta = json.loads(r.read().decode())
    with urllib.request.urlopen(f"{API}{exp_meta['download_url']}", timeout=30) as r:
        pdf_bytes = r.read()
    assert pdf_bytes[:4] == b"%PDF" and len(pdf_bytes) > 5000
    print(f"[PASS] PDF export & download -> {len(pdf_bytes):,} bytes valid PDF", flush=True)
    results["pdf_export_bytes"] = len(pdf_bytes)

    # 8. Clean up temporary production test rows so live history starts spotless
    for iid in created_ids:
        urllib.request.urlopen(urllib.request.Request(f"{API}/api/history/{iid}", method="DELETE"), timeout=15).read()
    print(f"[CLEAN] Removed {len(created_ids)} temporary production verification rows.", flush=True)

    out = ROOT / "reports" / "production_e2e_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL PRODUCTION E2E CHECKS PASSED! Saved -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
