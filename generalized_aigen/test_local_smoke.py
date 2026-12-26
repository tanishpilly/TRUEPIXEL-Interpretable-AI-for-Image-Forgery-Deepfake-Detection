#!/usr/bin/env python3
"""
Local CPU smoke tests for the isolated generalized_aigen package.
Zero image downloads, zero modifications to existing TRUEPIXEL files/checkpoints!
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generalized_aigen.dataset_streaming import (
    NativePatchTrainTransform,
    assert_not_test_only_benchmark,
    image_dhash_int,
    image_md5,
)
from generalized_aigen.model import MultiPatchEffNetB0, SingleCropEffNetB0, extract_native_patches


def main() -> int:
    # 1. Test-only benchmark firewall
    for bad in ("Lunahera/genimagepp", "HorizonTEL/AIGIBench", "Anahera/Genimage-plus-plus"):
        try:
            assert_not_test_only_benchmark(bad)
            raise AssertionError(f"Should have blocked {bad}")
        except ValueError:
            pass
    assert_not_test_only_benchmark("OwensLab/CommunityForensics-Small")
    print("[PASS] Test-only benchmark firewall blocks GenImage++ and AIGIBench")

    # 2. Patch extraction across portrait, landscape, low-res, and tiny inputs
    cases = [
        ((728, 1600), 5, "in_domain"),
        ((800, 521), 5, "in_domain"),
        ((180, 180), 5, "low_resolution"),
        ((32, 32), 5, "out_of_domain_tiny"),
    ]
    for (w, h), n, expected_dom in cases:
        im = Image.fromarray(np.random.randint(0, 255, (h, w, 3), dtype=np.uint8))
        patches, dom = extract_native_patches(im, patch_size=224, num_patches=n)
        assert dom == expected_dom, f"Expected {expected_dom}, got {dom} for {w}x{h}"
        assert all(p.size == (224, 224) for p in patches)
        expected_len = 1 if (expected_dom == "out_of_domain_tiny" or w == h and min(w, h) < 224) else n
        assert len(patches) == expected_len, f"Expected {expected_len}, got {len(patches)} for {w}x{h}"
    print("[PASS] Native patch extraction verified across portrait/landscape/low-res/tiny")

    # 3. Training transform output shape
    tf = NativePatchTrainTransform(224)
    t_out = tf(Image.fromarray(np.random.randint(0, 255, (600, 900, 3), dtype=np.uint8)))
    assert tuple(t_out.shape) == (3, 224, 224)
    print("[PASS] NativePatchTrainTransform verified: (3, 224, 224)")

    # 4. Forward + checkpoint export/reload parity for BOTH Baseline and MultiPatch
    device = torch.device("cpu")
    im_demo = Image.fromarray(np.random.randint(0, 255, (512, 768, 3), dtype=np.uint8))
    base = SingleCropEffNetB0(pretrained=False).eval()
    mp = MultiPatchEffNetB0(pretrained=False, num_patches=5).eval()

    rb = base.predict_pil(im_demo, device)
    rm = mp.predict_pil(im_demo, device)
    assert rb["num_patches"] == 1 and rm["num_patches"] == 5 and len(rm["patch_scores"]) == 5

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_mp.pt"
        torch.save({"state_dict": mp.state_dict()}, p)
        mp2 = MultiPatchEffNetB0(pretrained=False, num_patches=5).eval()
        mp2.load_state_dict(torch.load(p, map_location=device, weights_only=False)["state_dict"])
        rm2 = mp2.predict_pil(im_demo, device)
        assert abs(rm["raw_score"] - rm2["raw_score"]) < 1e-6
    print(f"[PASS] SingleCropEffNetB0 & MultiPatchEffNetB0 export/reload parity verified (raw={rm['raw_score']}, std={rm['patch_std']})")

    # 5. Notebook JSON validity
    nb_path = ROOT / "generalized_aigen" / "TRUEPIXEL_Generalized_AIGen_Pilot.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5
    print(f"[PASS] Colab/Kaggle notebook JSON valid ({len(nb['cells'])} cells)")

    print("\n=== ALL GENERALIZED_AIGEN LOCAL SMOKE TESTS PASSED! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
