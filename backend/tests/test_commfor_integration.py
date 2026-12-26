"""
TRUEPIXEL — CommFor-384 Primary High-Res AI Detector Integration Tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.forensic.evidence_fusion import build_fusion_uncertainty_and_graph
from backend.models.commfor_ai_detector import AI_NEG_THRESHOLD, AI_POS_THRESHOLD, CommForAIDetector


def test_missing_weights_graceful():
    det = CommForAIDetector(weights_path=PROJECT_ROOT / "candidate_models" / "does_not_exist.safetensors")
    assert det.loaded is False
    res = det.predict(Image.fromarray(np.zeros((384, 384, 3), dtype=np.uint8)))
    assert res["status"] == "unavailable" and res["score"] is None
    print("[PASS] CommFor-384 missing weights return unavailable gracefully")


def test_preprocessing_and_load_exact():
    det = CommForAIDetector()
    assert det.loaded is True and det.calibrated is True
    # Verify exact upstream Resize(440, BILINEAR) -> CenterCrop(384)
    tfs = det.transform.transforms
    assert isinstance(tfs[0], transforms.Resize) and tfs[0].size == 440
    assert tfs[0].interpolation == transforms.InterpolationMode.BILINEAR
    assert isinstance(tfs[1], transforms.CenterCrop) and tfs[1].size == (384, 384)
    assert isinstance(tfs[2], transforms.ToTensor)
    assert isinstance(tfs[3], transforms.Normalize)
    assert list(tfs[3].mean) == [0.485, 0.456, 0.406]
    assert list(tfs[3].std) == [0.229, 0.224, 0.225]
    print(f"[PASS] CommFor-384 loaded strict=True with exact upstream preprocessing ({det.version})")


def test_three_zone_fusion_and_separate_manipulation():
    inv = {"filename": "edited.png", "sha256": "f" * 64, "width": 800, "height": 521, "image_format": "PNG"}
    fors = [{"test_name": "noise", "indicator_level": "low", "signal_score": 0.2, "summary": "", "suspicious_regions": [], "limitations": []}]

    # 1. Real spliced photo: CommFor says real (0.27), CASIA says tampered (0.87) -> MUST stay REAL IMAGE + separate manipulation!
    dets_splice = [
        {"detector_name": "commfor_ai_detector", "status": "completed", "predicted_label": "real", "score": 0.27, "probabilities": {"raw_ai_generated": 0.004}, "model_version": "cf", "limitations": []},
        {"detector_name": "forgery_detector", "status": "completed", "predicted_label": "tampered", "score": 0.87, "probabilities": {"raw_tampered": 0.94}, "model_version": "casia", "limitations": []},
        {"detector_name": "ai_generated_detector", "status": "completed", "predicted_label": "real", "score": 0.01, "probabilities": {"raw_ai_generated": 0.01}, "model_version": "cifake", "limitations": []},
    ]
    fu, _un, _gr = build_fusion_uncertainty_and_graph(inv, dets_splice, fors, [], [])
    assert fu["final_verdict"] == "REAL IMAGE", f"Got {fu['final_verdict']}"
    assert fu["manipulation_finding"]["status"] == "tampered"
    assert fu["score_breakdown"]["cifake_domain_status"] == "out_of_domain_downscaled"

    # 2. High-res AI image: CommFor >= 0.65 -> AI-GENERATED IMAGE (even when OOD CIFAKE says real!)
    dets_ai = [
        {"detector_name": "commfor_ai_detector", "status": "completed", "predicted_label": "ai_generated", "score": 0.91, "probabilities": {"raw_ai_generated": 0.72}, "model_version": "cf", "limitations": []},
        {"detector_name": "forgery_detector", "status": "completed", "predicted_label": "authentic", "score": 0.12, "probabilities": {"raw_tampered": 0.05}, "model_version": "casia", "limitations": []},
        {"detector_name": "ai_generated_detector", "status": "completed", "predicted_label": "real", "score": 0.06, "probabilities": {"raw_ai_generated": 0.06}, "model_version": "cifake", "limitations": []},
    ]
    fu_ai, _un_ai, _gr_ai = build_fusion_uncertainty_and_graph(inv, dets_ai, fors, [], [])
    assert fu_ai["final_verdict"] == "AI-GENERATED IMAGE"

    # 3. Borderline image: 0.35 < score < 0.65 -> INCONCLUSIVE
    dets_mid = [
        {"detector_name": "commfor_ai_detector", "status": "completed", "predicted_label": "inconclusive", "score": 0.52, "probabilities": {"raw_ai_generated": 0.03}, "model_version": "cf", "limitations": []},
    ]
    fu_mid, un_mid, _ = build_fusion_uncertainty_and_graph(inv, dets_mid, fors, [], [])
    assert fu_mid["final_verdict"] == "INCONCLUSIVE" and un_mid["is_inconclusive"] is True
    assert AI_NEG_THRESHOLD == 0.35 and AI_POS_THRESHOLD == 0.65
    print("[PASS] 3-zone fusion & separate manipulation findings verified")


def test_real_demo_samples_end_to_end():
    det = CommForAIDetector()
    samples = [
        ("A_casia_authentic.jpg", "real"),
        ("B_casia_splicing.png", "real"),
        ("C_casia_copymove.png", "real"),
        ("F_casia_ambiguous.jpg", "real"),
    ]
    for fname, expected in samples:
        im = Image.open(PROJECT_ROOT / "runtime" / "demo_samples" / fname)
        res = det.predict(im)
        assert res["predicted_label"] == expected, f"{fname}: expected {expected}, got {res['predicted_label']} (score={res['score']})"
    print("[PASS] Demo real & edited CASIA samples all classified 'real' on AI-gen check")


if __name__ == "__main__":
    test_missing_weights_graceful()
    test_preprocessing_and_load_exact()
    test_three_zone_fusion_and_separate_manipulation()
    test_real_demo_samples_end_to_end()
    print("\nALL COMMFOR-384 INTEGRATION TESTS PASSED!")
