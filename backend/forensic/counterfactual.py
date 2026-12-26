"""
Counterfactual Investigation Engine.

Perturbation-based explanation: lets users select a bounding region,
masks it with one or multiple strategies (blur, mean_fill, noise_fill, gray_patch),
reruns the classifier, and measures the exact prediction shift.

IMPORTANT: Perturbation sensitivity is NOT proof that the region was manipulated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


MASK_METHODS = ("blur", "mean_fill", "noise_fill", "gray_patch")


def apply_region_mask(
    img: Image.Image,
    region: dict[str, float],
    method: str = "blur",
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Mask normalized box (x, y, w, h) in [0, 1] using the chosen method."""
    rgb = img.convert("RGB")
    W, H = rgb.size
    x = max(0.0, min(0.98, float(region.get("x", 0.25))))
    y = max(0.0, min(0.98, float(region.get("y", 0.25))))
    rw = max(0.02, min(1.0 - x, float(region.get("w", 0.25))))
    rh = max(0.02, min(1.0 - y, float(region.get("h", 0.25))))

    x0, y0 = int(round(x * W)), int(round(y * H))
    x1, y1 = max(x0 + 4, min(W, int(round((x + rw) * W)))), max(y0 + 4, min(H, int(round((y + rh) * H))))
    box = (x0, y0, x1, y1)

    out = rgb.copy()
    patch = out.crop(box)

    if method == "blur":
        masked_patch = patch.filter(ImageFilter.GaussianBlur(radius=max(10.0, min(W, H) * 0.04)))
    elif method == "mean_fill":
        arr = np.asarray(rgb, dtype=np.float32)
        mean_col = tuple(int(c) for c in arr.mean(axis=(0, 1)))
        masked_patch = Image.new("RGB", patch.size, mean_col)
    elif method == "noise_fill":
        rng = np.random.default_rng(seed=42)
        arr = np.asarray(rgb, dtype=np.float32)
        mu = arr.mean(axis=(0, 1))
        sd = arr.std(axis=(0, 1)).clip(12.0, 60.0)
        noise = np.clip(rng.normal(mu, sd, size=(patch.size[1], patch.size[0], 3)), 0, 255).astype(np.uint8)
        masked_patch = Image.fromarray(noise)
    else:  # gray_patch
        masked_patch = Image.new("RGB", patch.size, (128, 128, 128))

    out.paste(masked_patch, box)
    return out, box


def save_counterfactual_overlay(
    masked_img: Image.Image,
    box: tuple[int, int, int, int],
    out_path: Path,
) -> None:
    vis = masked_img.copy()
    draw = ImageDraw.Draw(vis)
    draw.rectangle(box, outline=(0, 238, 255), width=4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path, format="PNG")


def run_counterfactual_investigation(
    original_img: Image.Image,
    region: dict[str, float],
    predict_fn: Callable[[Image.Image, bool], dict[str, Any]],
    detector_name: str,
    mask_method: str = "compare_all",
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run single-method or all-method counterfactual comparison for a selected region."""
    base = predict_fn(original_img, False)
    orig_label = base["label"]
    orig_prob = float(base["prob"])

    methods_to_run = list(MASK_METHODS) if mask_method == "compare_all" else [mask_method if mask_method in MASK_METHODS else "blur"]
    primary_method = methods_to_run[0]
    comparisons = []
    primary_masked_img = None
    primary_box = None

    for m in methods_to_run:
        m_img, box = apply_region_mask(original_img, region, method=m)
        pred = predict_fn(m_img, False)
        m_prob = float(pred["prob"])
        delta = m_prob - orig_prob
        comparisons.append(
            {
                "mask_method": m,
                "masked_label": pred["label"],
                "masked_prob": round(m_prob, 4),
                "delta_prob": round(delta, 4),
                "label_changed": pred["label"] != orig_label,
            }
        )
        if m == primary_method:
            primary_masked_img = m_img
            primary_box = box

    if out_path is not None and primary_masked_img is not None and primary_box is not None:
        save_counterfactual_overlay(primary_masked_img, primary_box, out_path)

    best = max(comparisons, key=lambda c: abs(c["delta_prob"]))
    direction = "decreased" if best["delta_prob"] < -0.01 else ("increased" if best["delta_prob"] > 0.01 else "barely changed")
    explanation = (
        f"Masking the selected region caused {detector_name}'s positive-class score to shift most under "
        f"'{best['mask_method']}' ({orig_prob:.3f} → {best['masked_prob']:.3f}, Δ = {best['delta_prob']:+.3f}; {direction}). "
        + (
            "The predicted class flipped, indicating this region carries substantial weight in the model's decision. "
            if best["label_changed"]
            else "The predicted class did not flip, suggesting the model relies on broader context or other regions as well. "
        )
        + "Note: This is a perturbation-based sensitivity explanation, NOT proof that the region was manipulated."
    )

    return {
        "detector_name": detector_name,
        "mask_method": mask_method,
        "region": {k: round(float(region.get(k, 0.25)), 4) for k in ("x", "y", "w", "h")},
        "original_label": orig_label,
        "original_prob": round(orig_prob, 4),
        "masked_label": best["masked_label"],
        "masked_prob": best["masked_prob"],
        "delta_prob": best["delta_prob"],
        "overlay_path": str(out_path) if out_path else None,
        "comparisons": comparisons,
        "explanation": explanation,
        "disclaimer": "Perturbation-based explanation only: sensitivity to masking does NOT establish forensic proof of tampering in that region.",
    }
