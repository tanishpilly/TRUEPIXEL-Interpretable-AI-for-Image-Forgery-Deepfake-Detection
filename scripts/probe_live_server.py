#!/usr/bin/env python3
"""Read-only probe comparing currently running 127.0.0.1:8000 and :5173 vs TRUEPIXEL_REGRESSION_RESULTS.json."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def multipart(field: str, filename: str, content: bytes, ctype: str):
    b = "----TPXLiveProbe7"
    body = (
        f"--{b}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + content + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def main() -> int:
    reg = {
        c["case"]: c
        for c in json.loads((ROOT / "TRUEPIXEL_REGRESSION_RESULTS.json").read_text(encoding="utf-8"))["cases"]
    }

    print("=== LIVE FRONTEND PROBE (http://127.0.0.1:5173/src/pages/ImageScannerPage.tsx) ===")
    try:
        fe_src = urllib.request.urlopen("http://127.0.0.1:5173/src/pages/ImageScannerPage.tsx", timeout=10).read().decode("utf-8", errors="replace")
        for kw in ("OUT OF DOMAIN", "ASPECT SHIFT", "IN DOMAIN", "score_breakdown"):
            print(f"  contains {kw!r}: {kw in fe_src}")
    except Exception as exc:
        print("  Frontend probe failed:", exc)

    print("\n=== LIVE BACKEND PROBE (http://127.0.0.1:8000) ===")
    probes = [
        ("A_casia_authentic", ROOT / "runtime/demo_samples/A_casia_authentic.jpg", "image/jpeg"),
        ("B_casia_splicing", ROOT / "runtime/demo_samples/B_casia_splicing.png", "image/png"),
        ("E_cifake_fake", ROOT / "runtime/demo_samples/E_cifake_fake.jpg", "image/jpeg"),
        ("I_user_whatsapp_jpeg", ROOT / "runtime/uploads/TPX-756800B871/original.jpeg", "image/jpeg"),
    ]
    all_fresh = True
    for key, fp, ct in probes:
        body, hdr = multipart("file", fp.name, fp.read_bytes(), ct)
        req = urllib.request.Request("http://127.0.0.1:8000/api/analyze", data=body, headers={"Content-Type": hdr}, method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            live = json.loads(r.read().decode())
        fusion = live.get("fusion") or {}
        has_sb = "score_breakdown" in fusion
        has_dom = any("domain_status" in f for f in (fusion.get("evidence_families") or []))
        exp = reg[key]
        reason_match = live["verdict_summary"] == exp["reasoning"]
        if not (has_sb and has_dom and reason_match):
            all_fresh = False
        print(f"  [{key}] verdict={live['final_verdict']} | has_score_breakdown={has_sb} | has_domain_status={has_dom} | REASON_MATCH={reason_match}")
        print(f"     LIVE: {live['verdict_summary'][:130]}")
        print(f"     REG : {exp['reasoning'][:130]}")

    print("\n=== OVERALL LIVE STATUS:", "FRESH CODE ACTIVE" if all_fresh else "STALE BACKEND DETECTED ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
