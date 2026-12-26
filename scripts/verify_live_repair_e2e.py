#!/usr/bin/env python3
"""Live E2E verification matrix against http://127.0.0.1:8000 for TRUEPIXEL CommFor-384 repair."""

from __future__ import annotations

import io
import json
import mimetypes
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8000"


def post_multipart(url: str, filename: str, raw: bytes) -> tuple[int, dict]:
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + raw + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8", errors="replace") or "{}")


def delete_inv(inv_id: str) -> None:
    try:
        req = urllib.request.Request(f"{API}/api/history/{inv_id}", method="DELETE")
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def jpeg_bytes(path: Path, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def main() -> int:
    # 1. Test cases across categories
    a_path = ROOT / "runtime/demo_samples/A_casia_authentic.jpg"
    cases = [
        ("A_casia_authentic", a_path.name, a_path.read_bytes(), "REAL IMAGE"),
        ("A_casia_auth_q65", "A_casia_auth_q65.jpg", jpeg_bytes(a_path, 65), None),
        ("B_casia_splicing", "B_casia_splicing.png", (ROOT / "runtime/demo_samples/B_casia_splicing.png").read_bytes(), "REAL IMAGE"),
        ("C_casia_copymove", "C_casia_copymove.png", (ROOT / "runtime/demo_samples/C_casia_copymove.png").read_bytes(), "REAL IMAGE"),
        ("D_cifake_real_32", "D_cifake_real.jpg", (ROOT / "runtime/demo_samples/D_cifake_real.jpg").read_bytes(), "REAL IMAGE"),
        ("E_cifake_fake_32", "E_cifake_fake.jpg", (ROOT / "runtime/demo_samples/E_cifake_fake.jpg").read_bytes(), "AI-GENERATED IMAGE"),
        ("F_casia_ambiguous", "F_casia_ambiguous.jpg", (ROOT / "runtime/demo_samples/F_casia_ambiguous.jpg").read_bytes(), "REAL IMAGE"),
        ("USER_WhatsApp_2.32", "wa_232.jpeg", (ROOT / "runtime/uploads/TPX-756800B871/original.jpeg").read_bytes(), None),
        ("USER_WhatsApp_2.29", "wa_229.jpeg", (ROOT / "runtime/uploads/TPX-6A9C009067/original.jpeg").read_bytes(), None),
        ("USER_test1_png", "test1.png", (ROOT / "runtime/uploads/TPX-06CAD41323/original.png").read_bytes(), None),
        ("USER_dbms_poster", "dbms_poster.jpeg", (ROOT / "runtime/uploads/TPX-9D97F54E62/original.jpeg").read_bytes(), None),
    ]

    print(f"{'Case':20s} | {'Size':10s} | {'Verdict':19s} | {'PrimaryAI':22s} | {'Score(raw)':15s} | {'CASIA':16s} | {'Check'}")
    print("-" * 126)
    rows = []
    created_ids = []
    failures = 0

    for cid, fname, raw, expected in cases:
        st, d = post_multipart(f"{API}/api/analyze", fname, raw)
        assert st == 200, f"{cid} returned HTTP {st}: {d}"
        created_ids.append(d["id"])
        sb = (d.get("fusion") or {}).get("score_breakdown") or {}
        mf = (d.get("fusion") or {}).get("manipulation_finding") or {}
        verdict = d.get("final_verdict")
        pdet = sb.get("primary_ai_detector") or "none"
        ps = sb.get("primary_ai_score")
        praw = sb.get("primary_ai_raw_score")
        casia_str = f"{mf.get('status')}({mf.get('score')})"
        ok = True if expected is None else (verdict == expected)
        if not ok:
            failures += 1
        mark = "PASS" if ok else f"FAIL(exp={expected})"
        score_str = f"{ps:.3f}({praw:.3f})" if (ps is not None and praw is not None) else "N/A"
        print(f"{cid:20s} | {d['width']}x{d['height']:<5} | {verdict:19s} | {pdet:22s} | {score_str:15s} | {casia_str:16s} | {mark}", flush=True)
        rows.append({
            "case": cid,
            "size": [d["width"], d["height"]],
            "format": d["image_format"],
            "verdict": verdict,
            "expected": expected,
            "passed": ok,
            "primary_ai_detector": pdet,
            "primary_ai_model_version": sb.get("primary_ai_model_version"),
            "primary_ai_score": ps,
            "primary_ai_raw_score": praw,
            "commfor_domain_status": sb.get("commfor_domain_status"),
            "cifake_domain_status": sb.get("cifake_domain_status"),
            "manipulation_status": mf.get("status"),
            "casia_score": mf.get("score"),
            "uncertainty_level": (d.get("uncertainty") or {}).get("level"),
            "sha256_prefix": d["sha256"][:16],
        })

    # Verify B_casia_splicing keeps separate manipulation = tampered
    b_row = next(r for r in rows if r["case"] == "B_casia_splicing")
    assert b_row["verdict"] == "REAL IMAGE" and b_row["manipulation_status"] == "tampered", f"Spliced real photo wrong: {b_row}"
    print("[PASS] Spliced real photo correctly stayed REAL IMAGE with separate CASIA manipulation='tampered'")

    # 2. Verify invalid upload returns HTTP 400
    st_bad, _ = post_multipart(f"{API}/api/analyze", "bad.jpg", b"not-a-valid-image-file")
    assert st_bad == 400, f"Expected 400 for invalid image, got {st_bad}"
    print("[PASS] Invalid upload rejected with HTTP 400")

    # 3. Verify /api/analyze/ai-generated auto-routing + explicit model param
    st_auto_hi, d_auto_hi = post_multipart(f"{API}/api/analyze/ai-generated", "B_casia_splicing.png", (ROOT / "runtime/demo_samples/B_casia_splicing.png").read_bytes())
    assert st_auto_hi == 200 and d_auto_hi["detector_name"] == "commfor_ai_detector"
    st_auto_32, d_auto_32 = post_multipart(f"{API}/api/analyze/ai-generated", "E_cifake_fake.jpg", (ROOT / "runtime/demo_samples/E_cifake_fake.jpg").read_bytes())
    assert st_auto_32 == 200 and d_auto_32["detector_name"] == "ai_generated_detector"
    print("[PASS] /api/analyze/ai-generated auto-routes high-res -> CommFor-384 and 32x32 -> CIFAKE")

    # 4. Verify PDF export works on first created investigation, then clean up test DB rows
    inv0 = created_ids[0]
    req_pdf = urllib.request.Request(f"{API}/api/report/{inv0}/export?format=pdf", method="POST")
    with urllib.request.urlopen(req_pdf, timeout=20) as r:
        pdf_meta = json.loads(r.read().decode())
    with urllib.request.urlopen(f"{API}{pdf_meta['download_url']}", timeout=20) as r:
        pdf_bytes = r.read()
    assert pdf_bytes[:4] == b"%PDF" and len(pdf_bytes) > 5000
    print(f"[PASS] PDF export generated cleanly ({len(pdf_bytes):,} bytes)")

    # 5. Clean up temporary E2E rows from DB so user's investigation history stays pristine
    for iid in created_ids:
        delete_inv(iid)
    print(f"[CLEAN] Removed {len(created_ids)} temporary E2E test rows from SQLite history.")

    # Save JSON summary
    out = ROOT / "reports" / "live_repair_e2e_results.json"
    out.write_text(json.dumps({"rows": rows, "failures": failures, "invalid_http_status": st_bad, "pdf_bytes": len(pdf_bytes)}, indent=2), encoding="utf-8")
    print(f"Saved -> {out} | failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
