#!/usr/bin/env python3
import json
import sqlite3
from pathlib import Path

db = Path(r"C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL\runtime\truepixel.db")
conn = sqlite3.connect(str(db))
conn.row_factory = sqlite3.Row
cur = conn.cursor()

rows = cur.execute(
    "SELECT id, filename, source_type, width, height, image_format, final_verdict, verdict_summary, uncertainty_json, created_at "
    "FROM investigations ORDER BY created_at DESC LIMIT 60"
).fetchall()

print(f"=== TOTAL INVESTIGATIONS IN DB: {len(rows)} ===\n")
for r in rows:
    dets = cur.execute(
        "SELECT detector_name, model_version, status, predicted_label, score, probabilities_json FROM detector_results WHERE investigation_id=?",
        (r["id"],),
    ).fetchall()
    fors = cur.execute(
        "SELECT test_name, signal_score, indicator_level FROM forensic_results WHERE investigation_id=?",
        (r["id"],),
    ).fetchall()
    unc = json.loads(r["uncertainty_json"] or "{}")
    d_list = []
    for d in dets:
        pj = json.loads(d["probabilities_json"] or "{}")
        rk = "raw_tampered" if d["detector_name"] == "forgery_detector" else "raw_ai_generated"
        d_list.append(f"{d['detector_name']}={d['score']} (raw={pj.get(rk)}, {d['predicted_label']}, {d['model_version']})")
    f_dict = {f["test_name"]: f["signal_score"] for f in fors if f["signal_score"] is not None}
    flags = [fl["code"] for fl in unc.get("flags", [])]
    print(f"[{r['id']}] {r['source_type']} | {r['filename']} | {r['width']}x{r['height']} {r['image_format']} | {r['created_at']}")
    print(f"   VERDICT: {r['final_verdict']} (unc={unc.get('level')}) | REASON: {r['verdict_summary']}")
    print(f"   DETECTORS: {' || '.join(d_list)}")
    print(f"   PIXELDNA: {f_dict}")
    print(f"   FLAGS: {flags}\n")
