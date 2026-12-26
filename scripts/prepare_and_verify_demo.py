#!/usr/bin/env python3
"""
TRUEPIXEL — Final Live Demo Preparation & Verification Script.

1. Verifies active checkpoints & calibration files (CASIA V2 EfficientNet-B0
   default, CASIA V1 intact rollback, CIFAKE CifakeResNet32 intact).
2. Selects strictly UNTOUCHED test-set images into runtime/demo_samples/:
     A. Authentic CASIA (from V2 grouped test split)
     B. Splicing CASIA Tp_D (from V2 grouped test split)
     C. Copy-Move CASIA Tp_S (from V2 grouped test split)
     D. CIFAKE REAL (from official CIFAKE test split)
     E. CIFAKE FAKE (from official CIFAKE test split)
     F. Ambiguous CASIA (borderline score in V2 grouped test split)
   Preserves all original dataset files untouched.
3. Launches live FastAPI backend on http://127.0.0.1:8000 (isolated clean
   check), probes health/datasets/models, uploads ALL 6 samples via real
   multipart POST /api/analyze, runs Cross-Exam on B (splicing) & tests:
     G. Invalid image upload (HTTP 400)
     H. Missing-checkpoint fallback (isolated detector instances)
4. Exports fresh PDF dossier for B (splicing), extracts text with pypdf to
   verify ID, full SHA-256, both active model versions, uncertainty, limits.
5. Writes:
     - DEMO_SAMPLE_MANIFEST.md
     - FINAL_DEMO_TEST_RESULTS.json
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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import (
    AIGEN_METRICS_PATH,
    AIGEN_MODEL_PATH,
    AIGEN_TEMP_CAL_PATH,
    CASIA_DIR,
    CIFAKE_DIR,
    FORGERY_MODEL_PATH,
    FORGERY_V2_CAL_PATH,
    FORGERY_V2_METRICS_PATH,
    FORGERY_V2_MODEL_PATH,
    REPORTS_DIR,
    RUNTIME_DIR,
    USE_FORGERY_V2,
)
from backend.models.ai_generated_detector import AIGeneratedDetector
from backend.models.forgery_detector import ForgeryDetector

DEMO_DIR = RUNTIME_DIR / "demo_samples"
DEMO_DIR.mkdir(parents=True, exist_ok=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def multipart_body(field: str, filename: str, content: bytes, ctype: str = "image/jpeg") -> tuple[bytes, str]:
    boundary = "----TPXDemoBoundary99"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def main() -> int:
    # 1. Verify active configs, checkpoints & V1 rollback intact
    print("=== [1] CHECKPOINT & CALIBRATION VERIFICATION ===")
    model_files = {
        "use_forgery_v2": USE_FORGERY_V2,
        "casia_v2_checkpoint_exists": FORGERY_V2_MODEL_PATH.exists(),
        "casia_v2_checkpoint_bytes": FORGERY_V2_MODEL_PATH.stat().st_size if FORGERY_V2_MODEL_PATH.exists() else 0,
        "casia_v2_calibration_exists": FORGERY_V2_CAL_PATH.exists(),
        "casia_v2_calibration": json.loads(FORGERY_V2_CAL_PATH.read_text(encoding="utf-8")) if FORGERY_V2_CAL_PATH.exists() else None,
        "casia_v1_rollback_exists": FORGERY_MODEL_PATH.exists(),
        "casia_v1_rollback_bytes": FORGERY_MODEL_PATH.stat().st_size if FORGERY_MODEL_PATH.exists() else 0,
        "cifake_checkpoint_exists": AIGEN_MODEL_PATH.exists(),
        "cifake_checkpoint_bytes": AIGEN_MODEL_PATH.stat().st_size if AIGEN_MODEL_PATH.exists() else 0,
        "cifake_calibration_exists": AIGEN_TEMP_CAL_PATH.exists(),
        "cifake_calibration": json.loads(AIGEN_TEMP_CAL_PATH.read_text(encoding="utf-8")) if AIGEN_TEMP_CAL_PATH.exists() else None,
    }
    assert model_files["casia_v2_checkpoint_exists"] and model_files["casia_v1_rollback_exists"] and model_files["cifake_checkpoint_exists"]
    print("  Active CASIA V2 + V1 rollback + CIFAKE checkpoints verified.")

    # 2. Pick strictly untouched V2 test-set images (scan a fast slice of test items)
    print("\n=== [2] SELECTING UNTOUCHED TEST-SET DEMO SAMPLES ===")
    split_data = json.loads((REPORTS_DIR / "casia_grouped_split.json").read_text(encoding="utf-8"))
    te_items = split_data["splits"]["test"]
    au_cands = [x for x in te_items if x["label"] == 0][:25]
    spl_cands = [x for x in te_items if x["subtype"] == "splicing_Tp_D"][:25]
    cm_cands = [x for x in te_items if x["subtype"] == "copy_move_Tp_S"][:25]

    forg_det = ForgeryDetector()
    assert forg_det.is_v2 and forg_det.version == "casia2-efficientnet_b0-grouped-v2-20261226"

    # Find best authentic (low score), splicing (high score), copy-move (high score), and ambiguous (closest to 0.50)
    def score_list(cands):
        out = []
        for c in cands:
            p = Path(c["path"])
            if not p.exists():
                continue
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                sz = rgb.size
                r = forg_det.predict(rgb, want_cam=False)
            out.append({**c, "score": r["score"], "raw_score": r["raw_score"], "size": list(sz)})
        return out

    au_scored = sorted(score_list(au_cands), key=lambda x: x["score"])
    spl_scored = sorted(score_list(spl_cands), key=lambda x: -x["score"])
    cm_scored = sorted(score_list(cm_cands), key=lambda x: -x["score"])
    amb_pool = au_scored + spl_scored + cm_scored
    amb_scored = sorted(amb_pool, key=lambda x: abs(x["score"] - 0.50))

    # Avoid reusing the exact same image for Ambiguous if possible
    chosen_au = au_scored[0]
    chosen_spl = spl_scored[0]
    chosen_cm = cm_scored[0]
    used_names = {chosen_au["filename"], chosen_spl["filename"], chosen_cm["filename"]}
    chosen_amb = next(x for x in amb_scored if x["filename"] not in used_names)

    # Locate optional GT masks for splicing & copy-move (for reference documentation only)
    gt_dir = None
    for dp, dns, _ in os.walk(CASIA_DIR):
        for d in dns:
            if "groundtruth" in d.lower():
                gt_dir = Path(dp) / d
                break

    def find_gt_mask(src_filename: str) -> str | None:
        if not gt_dir:
            return None
        stem = Path(src_filename).stem
        cand = gt_dir / f"{stem}_gt.png"
        return str(cand) if cand.exists() else None

    # Copy official CIFAKE test images directly from datasets/CIFAKE/test/
    cif_real_src = sorted((CIFAKE_DIR / "test" / "REAL").iterdir())[0]
    cif_fake_src = sorted((CIFAKE_DIR / "test" / "FAKE").iterdir())[0]

    selected_specs = [
        ("A_authentic_casia", "A_casia_authentic.jpg", Path(chosen_au["path"]), "CASIA 2.0", "V2 grouped test split (0 source/donor leak)", "authentic (Au)", None),
        ("B_splicing_casia", "B_casia_splicing.jpg", Path(chosen_spl["path"]), "CASIA 2.0", "V2 grouped test split (0 source/donor leak)", "tampered splicing (Tp_D)", find_gt_mask(chosen_spl["filename"])),
        ("C_copymove_casia", "C_casia_copymove.jpg", Path(chosen_cm["path"]), "CASIA 2.0", "V2 grouped test split (0 source/donor leak)", "tampered copy-move (Tp_S)", find_gt_mask(chosen_cm["filename"])),
        ("D_cifake_real", "D_cifake_real.jpg", cif_real_src, "CIFAKE", "Official CIFAKE test split (32x32)", "real (REAL)", None),
        ("E_cifake_fake", "E_cifake_fake.jpg", cif_fake_src, "CIFAKE", "Official CIFAKE test split (32x32)", "ai_generated (FAKE)", None),
        ("F_ambiguous_casia", "F_casia_ambiguous.jpg", Path(chosen_amb["path"]), "CASIA 2.0", "V2 grouped test split (0 source/donor leak)", f"{chosen_amb['subtype']} (borderline ~0.5)", find_gt_mask(chosen_amb["filename"])),
    ]

    # Save exact copies cleanly into runtime/demo_samples/ (converting TIF to JPEG preview copy ONLY if needed? Actually preserve raw bytes when JPEG, save PNG copy when TIF so browser drag-drop works universally!)
    manifest_entries = []
    for key, out_name, src_path, dataset, split_name, true_lbl, gt_path in selected_specs:
        dest_name = out_name
        if src_path.suffix.lower() in (".tif", ".tiff", ".bmp"):
            dest_name = Path(out_name).with_suffix(".png").name
            dest_path = DEMO_DIR / dest_name
            with Image.open(src_path) as im:
                im.convert("RGB").save(dest_path, format="PNG")
            note_copy = f"Lossless PNG copy of original {src_path.suffix} for universal browser upload"
        else:
            dest_path = DEMO_DIR / dest_name
            dest_path.write_bytes(src_path.read_bytes())
            note_copy = "Byte-exact copy of original source file"

        raw = dest_path.read_bytes()
        with Image.open(dest_path) as im:
            w, h = im.size
        gt_dest_name = None
        if gt_path:
            gt_dest_name = f"{Path(dest_name).stem}_gt_mask.png"
            (DEMO_DIR / gt_dest_name).write_bytes(Path(gt_path).read_bytes())

        manifest_entries.append({
            "case_key": key,
            "demo_filename": dest_name,
            "demo_path": str(dest_path),
            "original_source_filename": src_path.name,
            "dataset": dataset,
            "split": split_name,
            "ground_truth_label": true_lbl,
            "dimensions": f"{w}x{h}",
            "width": w,
            "height": h,
            "sha256": sha256_bytes(raw),
            "file_size_bytes": len(raw),
            "copy_note": note_copy,
            "gt_mask_file": gt_dest_name,
        })
        print(f"  [{key}] {dest_name} <- {src_path.name} ({w}x{h}, {split_name})")

    # 3. Missing-checkpoint fallback test (H) in isolation (active checkpoints untouched!)
    print("\n=== [3] CASE H: ISOLATED MISSING-CHECKPOINT FALLBACK ===")
    iso_im = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    mf = ForgeryDetector(model_path=ROOT / "trained_models" / "does_not_exist_v2.pt")
    ma = AIGeneratedDetector(model_path=ROOT / "trained_models" / "does_not_exist_cifake.pt")
    case_h = {
        "forgery_missing_status": mf.predict(iso_im)["status"],
        "aigen_missing_status": ma.predict(iso_im)["status"],
        "passed": (not mf.loaded and mf.predict(iso_im)["status"] == "unavailable" and not ma.loaded and ma.predict(iso_im)["status"] == "unavailable"),
    }
    assert case_h["passed"]
    print("  [PASS] Case H:", case_h)

    # 4. Launch live FastAPI server on port 8000 and run full demo test matrix A–G + PDF
    print("\n=== [4] LIVE FASTAPI VERIFICATION (http://127.0.0.1:8000) ===")
    os.chdir(ROOT)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = "http://127.0.0.1:8000"

    def get_json(path: str):
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return json.loads(r.read().decode())

    def post_json(path: str, body: dict):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.loads(r.read().decode())

    def upload_file(path: str, fpath: Path, ctype: str):
        body, hdr = multipart_body("file", fpath.name, fpath.read_bytes(), ctype)
        req = urllib.request.Request(base + path, data=body, headers={"Content-Type": hdr}, method="POST")
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.loads(r.read().decode())

    try:
        ready = False
        for _ in range(50):
            try:
                health = get_json("/api/health")
                ready = True
                break
            except Exception:
                time.sleep(0.5)
        assert ready, "Backend failed to start on port 8000"
        mstat = get_json("/api/models/status")
        dstat = get_json("/api/datasets/status")
        assert mstat["forgery_detector"]["model_version"] == "casia2-efficientnet_b0-grouped-v2-20261226"
        assert mstat["ai_generated_detector"]["model_version"] == "cifake-resnet32-v1-20261226"
        print("  [PASS] /api/health, /api/models/status, /api/datasets/status verified on port 8000!")

        live_results = []
        splicing_inv = None

        for entry in manifest_entries:
            fp = Path(entry["demo_path"])
            ctype = "image/png" if fp.suffix.lower() == ".png" else "image/jpeg"
            inv = upload_file("/api/analyze", fp, ctype)
            assert inv["sha256"] == entry["sha256"], "SHA-256 mismatch!"
            dets = {d["detector_name"]: d for d in inv["detectors"]}
            assert dets["forgery_detector"]["model_version"] == "casia2-efficientnet_b0-grouped-v2-20261226"
            assert dets["ai_generated_detector"]["model_version"] == "cifake-resnet32-v1-20261226"
            rec = {
                "case_key": entry["case_key"],
                "demo_filename": entry["demo_filename"],
                "dataset": entry["dataset"],
                "split": entry["split"],
                "ground_truth_label": entry["ground_truth_label"],
                "dimensions": entry["dimensions"],
                "investigation_id": inv["id"],
                "sha256": inv["sha256"],
                "sha256_verified": True,
                "casia_v2_score": dets["forgery_detector"]["score"],
                "casia_v2_raw": (dets["forgery_detector"]["probabilities"] or {}).get("raw_tampered"),
                "casia_v2_label": dets["forgery_detector"]["predicted_label"],
                "casia_v2_version": dets["forgery_detector"]["model_version"],
                "cifake_score": dets["ai_generated_detector"]["score"],
                "cifake_raw": (dets["ai_generated_detector"]["probabilities"] or {}).get("raw_ai_generated"),
                "cifake_label": dets["ai_generated_detector"]["predicted_label"],
                "cifake_version": dets["ai_generated_detector"]["model_version"],
                "final_verdict": inv["final_verdict"],
                "uncertainty_level": inv["uncertainty"]["level"],
                "uncertainty_flags": [f["code"] for f in inv["uncertainty"]["flags"]],
                "forensic_tests_count": len(inv["forensics"]),
                "graph_nodes": inv["graph"]["node_count"],
            }
            live_results.append(rec)
            print(f"  [{entry['case_key']}] id={inv['id']} | CASIA={rec['casia_v2_score']} ({rec['casia_v2_label']}) | CIFAKE={rec['cifake_score']} ({rec['cifake_v2_label'] if 'cifake_v2_label' in rec else rec['cifake_label']}) | verdict={rec['final_verdict']} | flags={rec['uncertainty_flags']}")
            if entry["case_key"] == "B_splicing_casia":
                splicing_inv = inv

        # Run Cross-Examination on B (splicing) so PDF includes it!
        assert splicing_inv is not None
        ce_res = post_json("/api/cross-examination/run", {"investigation_id": splicing_inv["id"], "detector": "forgery_detector"})
        ce = ce_res["cross_exam"]
        print(f"  [PASS] Cross-Examination on {splicing_inv['id']}: stability={ce['stability_score']}, flips={ce['prediction_flips']}, loc_stab={ce['localization_stability']}")

        # Case G: Invalid upload
        bad_body, bad_hdr = multipart_body("file", "invalid.jpg", b"NOT_VALID_IMAGE_BYTES", "image/jpeg")
        req = urllib.request.Request(base + "/api/analyze", data=bad_body, headers={"Content-Type": bad_hdr}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=15)
            raise AssertionError("Expected HTTP 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
            case_g = {"status_code": e.code, "passed": True}
        print("  [PASS] Case G (invalid upload): HTTP 400 rejected cleanly")

        # Verify SQLite persistence
        hist = get_json("/api/history?limit=100")
        hist_ids = {h["id"] for h in hist["items"]}
        for rec in live_results:
            assert rec["investigation_id"] in hist_ids
        print(f"  [PASS] SQLite persistence verified ({len(live_results)}/6 demo cases present; total DB rows={hist['total']})")

        # Export fresh PDF dossier for B_splicing_casia & audit its text
        bid = splicing_inv["id"]
        exp = post_json(f"/api/report/{bid}/export?format=pdf", {})
        pdf_path = RUNTIME_DIR / "reports" / f"{bid}_forensic_report.pdf"
        assert pdf_path.exists()
        reader = PdfReader(str(pdf_path))
        pdf_text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        pdf_audit = {
            "pdf_path": str(pdf_path),
            "pdf_bytes": pdf_path.stat().st_size,
            "page_count": len(reader.pages),
            "has_investigation_id": bid in pdf_text,
            "has_full_sha256": splicing_inv["sha256"] in pdf_text,
            "has_casia_v2_version": "casia2-efficientnet_b0-grouped-v2-20261226" in pdf_text,
            "has_cifake_version": "cifake-resnet32-v1-20261226" in pdf_text,
            "has_cross_exam_section": "Cross-Examination" in pdf_text,
            "has_uncertainty_section": "Uncertainty" in pdf_text,
            "has_limitations_section": "Limitations" in pdf_text,
            "has_non_merge_caveat": "distinct tasks" in pdf_text.lower(),
        }
        assert all(v for k, v in pdf_audit.items() if k.startswith("has_")), f"PDF audit failed: {pdf_audit}"
        print("  [PASS] Fresh PDF dossier verified:", pdf_audit)

        # Verify all X-Ray & PixelDNA overlays return HTTP 200
        urls = [splicing_inv["image_url"]]
        urls += [d["heatmap_url"] for d in splicing_inv["detectors"] if d.get("heatmap_url")]
        urls += [f["overlay_url"] for f in splicing_inv["forensics"] if f.get("overlay_url")]
        for u in urls:
            with urllib.request.urlopen(base + u, timeout=15) as r:
                assert r.status == 200
        print(f"  [PASS] All {len(urls)} image/overlay URLs returned HTTP 200.")

        # Save outputs
        final_json = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "health": health,
            "model_files": model_files,
            "models_status_summary": {
                "casia_version": mstat["forgery_detector"]["model_version"],
                "casia_arch": mstat["forgery_detector"]["architecture"],
                "casia_rollback_v1_available": mstat["forgery_detector"]["rollback_v1_available"],
                "cifake_version": mstat["ai_generated_detector"]["model_version"],
                "cifake_arch": mstat["ai_generated_detector"]["architecture"],
            },
            "demo_manifest": manifest_entries,
            "live_matrix_A_to_F": live_results,
            "cross_exam_on_B_splicing": {k: ce[k] for k in ("stability_score", "consistency_rate", "mean_abs_delta", "prediction_flips", "localization_stability")},
            "case_G_invalid_upload": case_g,
            "case_H_missing_checkpoint_fallback": case_h,
            "sqlite_total_records": hist["total"],
            "pdf_audit": pdf_audit,
            "media_urls_verified": len(urls),
        }
        (ROOT / "FINAL_DEMO_TEST_RESULTS.json").write_text(json.dumps(final_json, indent=2), encoding="utf-8")

        # Write DEMO_SAMPLE_MANIFEST.md
        lines = [
            "# TRUEPIXEL — Demo Sample Manifest",
            "",
            f"Prepared: `{final_json['generated_at']}` | Location: `runtime/demo_samples/`",
            "",
            "All CASIA samples come strictly from the **untouched V2 source-grouped test split** (0 host & 0 donor overlap with training). All CIFAKE samples come strictly from the **official CIFAKE test split**. Original dataset files remain untouched.",
            "",
            "| Case | Demo File | Original File | Dataset & Split | Ground Truth | Size | SHA-256 (prefix) | Live Verdict |",
            "| --- | --- | --- | --- | --- | :---: | --- | --- |",
        ]
        res_map = {r["case_key"]: r for r in live_results}
        for e in manifest_entries:
            r = res_map[e["case_key"]]
            lines.append(
                f"| `{e['case_key']}` | `{e['demo_filename']}` | `{e['original_source_filename']}` | {e['dataset']} — {e['split']} | {e['ground_truth_label']} | `{e['dimensions']}` | `{e['sha256'][:16]}…` | **{r['final_verdict']}** |"
            )
        lines += [
            "",
            "## Live Detector Outputs (Val-Calibrated Scores)",
            "",
            "| Case | CASIA V2 (`EfficientNet-B0`) | CIFAKE (`CifakeResNet32`) | Uncertainty Flags |",
            "| --- | --- | --- | --- |",
        ]
        for r in live_results:
            lines.append(
                f"| `{r['case_key']}` | `{r['casia_v2_score']:.4f}` (`{r['casia_v2_label']}`) | `{r['cifake_score']:.4f}` (`{r['cifake_label']}`) | `{', '.join(r['uncertainty_flags'])}` |"
            )
        (ROOT / "DEMO_SAMPLE_MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
        print("\n=== FINAL DEMO PREPARATION & VERIFICATION PASSED! ===")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
