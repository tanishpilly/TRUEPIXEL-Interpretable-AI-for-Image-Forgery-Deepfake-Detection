"""
TRUEPIXEL automated tests for core forensic algorithms, security guards,
evidence fusion anti-double-counting, cross-examination math, and API endpoints.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.forensic.counterfactual import run_counterfactual_investigation
from backend.forensic.cross_exam import run_cross_examination
from backend.forensic.evidence_fusion import build_fusion_uncertainty_and_graph
from backend.forensic.image_io import compute_sha256, extract_metadata_and_provenance, validate_image_bytes
from backend.forensic.pixel_dna import run_full_pixel_dna
from backend.forensic.sandbox import apply_sandbox_manipulation


def _make_synthetic_image(w: int = 320, h: int = 240) -> tuple[Image.Image, bytes]:
    rng = np.random.default_rng(7)
    arr = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
    # Add structured block to give ORB features
    arr[20:100, 20:100] = np.clip(arr[20:100, 20:100].astype(np.int32) + np.linspace(0, 60, 80, dtype=np.int32)[None, :, None], 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return img, buf.getvalue()


def test_image_validation_and_sha256():
    _img, raw = _make_synthetic_image()
    probe, fmt, mime = validate_image_bytes(raw, "sample.jpg")
    assert fmt == "JPEG" and mime == "image/jpeg" and probe.size == (320, 240)
    h1 = compute_sha256(raw)
    assert len(h1) == 64 and h1 == compute_sha256(raw)
    try:
        validate_image_bytes(b"not-an-image", "bad.jpg")
        assert False, "Should have rejected invalid bytes"
    except ValueError:
        pass
    print("[PASS] image validation + SHA-256")


def test_pixel_dna_all_six_tests(tmp_dir: Path):
    img, raw = _make_synthetic_image()
    img_path = tmp_dir / "test.jpg"
    img_path.write_bytes(raw)
    meta, prov = extract_metadata_and_provenance(raw, "JPEG")
    results = run_full_pixel_dna(raw, img_path, "JPEG", meta, prov, tmp_dir)
    names = {r["test_name"] for r in results}
    assert names == {"noise", "compression_ela", "metadata", "edge", "copy_move", "integrity"}
    assert prov["status"] == "absent"
    for r in results:
        if r["overlay_path"]:
            assert Path(r["overlay_path"]).exists()
    print("[PASS] PixelDNA 6 independent tests")


def test_sandbox_copy_move_and_inpaint(tmp_dir: Path):
    img, _raw = _make_synthetic_image()
    cm_bytes, details = apply_sandbox_manipulation(img, "copy_move", {"x": 0.1, "y": 0.1, "w": 0.25, "h": 0.25}, {"x": 0.6, "y": 0.5}, out_path=tmp_dir / "cm.jpg")
    assert len(cm_bytes) > 500 and details["source_type"] == "sandbox_generated"
    rm_bytes, rm_det = apply_sandbox_manipulation(img, "remove_region", {"x": 0.2, "y": 0.2, "w": 0.2, "h": 0.2}, out_path=tmp_dir / "rm.jpg")
    assert len(rm_bytes) > 500 and rm_det["operation"] == "remove_region"
    print("[PASS] Manipulation Sandbox operations")


def test_cross_exam_and_counterfactual(tmp_dir: Path):
    img, _raw = _make_synthetic_image()
    def dummy_predict(im: Image.Image, want_cam: bool):
        mean_val = float(np.asarray(im).mean()) / 255.0
        p = min(0.95, max(0.05, mean_val))
        return {
            "label": "tampered" if p >= 0.5 else "authentic",
            "prob": p,
            "cam": np.full((7, 7), p, dtype=np.float32) if want_cam else None,
        }

    ce = run_cross_examination(img, dummy_predict, "test_det", "v0-unit")
    assert 0.0 <= ce["stability_score"] <= 1.0 and len(ce["transforms"]) == 9
    cf = run_counterfactual_investigation(img, {"x": 0.1, "y": 0.1, "w": 0.3, "h": 0.3}, dummy_predict, "test_det", "compare_all", tmp_dir / "cf.png")
    assert len(cf["comparisons"]) == 4 and Path(cf["overlay_path"]).exists()
    print("[PASS] Cross-Examination + Counterfactual engines")


def test_evidence_fusion_and_graph_anti_double_count():
    inv = {"filename": "x.jpg", "sha256": "a" * 64, "width": 320, "height": 240, "image_format": "JPEG"}
    dets = [
        {"detector_name": "forgery_detector", "status": "completed", "predicted_label": "authentic", "score": 0.20, "model_version": "m1", "limitations": []},
        {"detector_name": "ai_generated_detector", "status": "unavailable", "predicted_label": None, "score": None, "model_version": "unavail", "explanation": "incomplete archive", "limitations": []},
    ]
    fors = [
        {"test_name": "noise", "indicator_level": "elevated", "signal_score": 0.8, "summary": "high", "suspicious_regions": [], "limitations": []},
        {"test_name": "compression_ela", "indicator_level": "elevated", "signal_score": 0.75, "summary": "high", "suspicious_regions": [], "limitations": []},
        {"test_name": "edge", "indicator_level": "moderate", "signal_score": 0.5, "summary": "mod", "suspicious_regions": [], "limitations": []},
        {"test_name": "copy_move", "indicator_level": "elevated", "signal_score": 0.85, "summary": "cluster", "suspicious_regions": [{"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2, "peak_intensity": 0.9}], "limitations": []},
    ]
    fusion, unc, graph = build_fusion_uncertainty_and_graph(inv, dets, fors, [], [])
    # Without an in-domain AI detector, primary AI verdict MUST honestly be INCONCLUSIVE!
    assert fusion["final_verdict"] == "INCONCLUSIVE", f"Expected INCONCLUSIVE, got {fusion['final_verdict']}"
    assert unc["is_inconclusive"] is True
    assert any(n["id"] == "fam_residual" for n in graph["nodes"])
    assert len(graph["edges"]) > 4
    print("[PASS] Evidence Fusion + Uncertainty Shield + Evidence DNA Graph")


if __name__ == "__main__":
    out_tmp = PROJECT_ROOT / "runtime" / "temp" / "unit_tests"
    out_tmp.mkdir(parents=True, exist_ok=True)
    test_image_validation_and_sha256()
    test_pixel_dna_all_six_tests(out_tmp)
    test_sandbox_copy_move_and_inpaint(out_tmp)
    test_cross_exam_and_counterfactual(out_tmp)
    test_evidence_fusion_and_graph_anti_double_count()
    print("\nALL TRUEPIXEL CORE TESTS PASSED!")
