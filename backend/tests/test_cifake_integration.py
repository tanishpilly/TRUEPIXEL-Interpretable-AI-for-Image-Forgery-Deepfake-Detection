"""
TRUEPIXEL — Phase 9 Integration Tests for CIFAKE AIGeneratedDetector & Dual-Model Pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import CIFAKE_DIR, REPORTS_DIR, TRAINED_MODELS_DIR
from backend.forensic.evidence_fusion import build_fusion_uncertainty_and_graph
from backend.models.ai_generated_detector import AIGeneratedDetector
from backend.models.forgery_detector import ForgeryDetector


def test_cifake_dataset_and_label_mapping():
    insp = json.loads((REPORTS_DIR / "cifake_inspection.json").read_text(encoding="utf-8"))
    assert insp["crc_passed"] is True
    assert insp["class_balance"]["train_total"] == 100000
    assert insp["class_balance"]["test_total"] == 20000
    assert insp["split_counts"]["train"]["REAL"]["corrupt_count"] == 0
    assert (CIFAKE_DIR).exists()
    print("[PASS] CIFAKE dataset structure & integrity verified")


def test_missing_checkpoint_honest_unavailable():
    fake_path = TRAINED_MODELS_DIR / "does_not_exist_999.pt"
    det = AIGeneratedDetector(model_path=fake_path)
    assert det.loaded is False
    im = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    res = det.predict(im)
    assert res["status"] == "unavailable" and res["score"] is None
    assert "CASIA" in res["explanation"]
    print("[PASS] Missing CIFAKE checkpoint gracefully returns unavailable (never substitutes CASIA)")


def test_trained_models_load_and_run_independently():
    forg = ForgeryDetector()
    aigen = AIGeneratedDetector()
    assert forg.loaded is True, "CASIA ForgeryDetector must remain loaded"
    assert aigen.loaded is True, "CIFAKE AIGeneratedDetector should be loaded after training"
    assert forg.version != aigen.version
    assert forg.class_names == ["authentic", "tampered"]
    assert aigen.class_names == ["real", "ai_generated"]

    # Native 32x32 input (no downscale warning)
    im32 = Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8))
    r32 = aigen.predict(im32)
    assert r32["status"] == "completed" and 0.0 <= r32["score"] <= 1.0
    assert r32["downscaled_from"] is None and r32["input_resolution"] == "32x32"

    # High-res 512x384 input (explicit downscale warning!)
    im_hi = Image.fromarray(np.full((384, 512, 3), 120, dtype=np.uint8))
    r_hi = aigen.predict(im_hi)
    assert r_hi["downscaled_from"] == [512, 384]
    assert "downscaled" in r_hi["explanation"].lower()
    print(f"[PASS] Independent dual models verified: CASIA={forg.version}, CIFAKE={aigen.version}")


def test_fusion_distinct_task_and_domain_mismatch():
    # Case 1: High-res 800x600 upload where in-domain CASIA=authentic (0.15), low PixelDNA,
    #         and OUT-OF-DOMAIN downscaled CIFAKE=ai_generated (0.85).
    #         CIFAKE MUST be flagged out-of-domain & excluded so it cannot override in-domain CASIA!
    inv_hi = {"filename": "photo.jpg", "sha256": "1" * 64, "width": 800, "height": 600, "image_format": "JPEG"}
    dets = [
        {"detector_name": "forgery_detector", "status": "completed", "predicted_label": "authentic", "score": 0.15, "model_version": "casia", "limitations": []},
        {"detector_name": "ai_generated_detector", "status": "completed", "predicted_label": "ai_generated", "score": 0.85, "model_version": "cifake", "limitations": []},
    ]
    fors = [{"test_name": "noise", "indicator_level": "low", "signal_score": 0.15, "summary": "", "suspicious_regions": [], "limitations": []}]
    fu1, un1, _ = build_fusion_uncertainty_and_graph(inv_hi, dets, fors, [], [])
    # Without CommFor-384, high-res AI-gen verdict MUST be INCONCLUSIVE (never substitutes CASIA or OOD CIFAKE!)
    assert fu1["final_verdict"] == "INCONCLUSIVE", f"Got {fu1['final_verdict']}"
    assert fu1["score_breakdown"]["cifake_domain_status"] == "out_of_domain_downscaled"
    assert any(f["code"] == "cifake_resolution_mismatch" for f in un1["flags"])
    assert any("OUT OF DOMAIN" in n["detail"] for n in fu1["neutral_notes"])

    # Case 2: Native 32x32 image where CIFAKE=ai_generated (0.85) is IN-DOMAIN and CASIA is 7x upscaled -> AI-GENERATED IMAGE!
    inv_32 = {"filename": "sample.png", "sha256": "2" * 64, "width": 32, "height": 32, "image_format": "PNG"}
    fu2, _un2, gr2 = build_fusion_uncertainty_and_graph(inv_32, dets, fors, [], [])
    assert fu2["final_verdict"] == "AI-GENERATED IMAGE"
    assert fu2["score_breakdown"]["casia_domain_status"] == "out_of_domain_upscaled"
    assert any("CIFAKE" in n["label"] for n in gr2["nodes"])
    print("[PASS] Evidence Fusion respects distinct tasks & excludes out-of-domain 32x32 CIFAKE from overriding verdict")


if __name__ == "__main__":
    test_cifake_dataset_and_label_mapping()
    test_missing_checkpoint_honest_unavailable()
    test_trained_models_load_and_run_independently()
    test_fusion_distinct_task_and_domain_mismatch()
    print("\nALL CIFAKE INTEGRATION TESTS PASSED!")
