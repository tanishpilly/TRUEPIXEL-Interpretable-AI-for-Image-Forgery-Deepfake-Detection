"""
PixelDNA Cross-Examination Engine.

Challenges a detector's baseline prediction under controlled, recorded
transformations (JPEG recompression, resizing, mild Gaussian blur, center crop).
Computes a documented, reproducible stability score distinguishing
classification stability from Grad-CAM attention stability.
"""

from __future__ import annotations

import io
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageFilter

from backend.forensic.gradcam import heatmap_similarity


def _apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _apply_resize(img: Image.Image, scale: float) -> Image.Image:
    w, h = img.size
    nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
    small = img.resize((nw, nh), Image.Resampling.BILINEAR)
    return small.resize((w, h), Image.Resampling.BILINEAR)


def _apply_blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def _apply_center_crop(img: Image.Image, keep_frac: float) -> Image.Image:
    w, h = img.size
    cw, ch = max(32, int(w * keep_frac)), max(32, int(h * keep_frac))
    x0 = (w - cw) // 2
    y0 = (h - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch))


TRANSFORM_SPECS: list[dict[str, Any]] = [
    {
        "id": "jpeg_q85",
        "name": "JPEG Recompression (Q=85)",
        "category": "compression",
        "params": {"quality": 85},
        "fn": lambda img: _apply_jpeg(img, 85),
        "align_cam": True,
        "limitation": "Light lossy recompression simulates standard web upload.",
    },
    {
        "id": "jpeg_q65",
        "name": "JPEG Recompression (Q=65)",
        "category": "compression",
        "params": {"quality": 65},
        "fn": lambda img: _apply_jpeg(img, 65),
        "align_cam": True,
        "limitation": "Moderate compression may erase subtle high-frequency manipulation traces.",
    },
    {
        "id": "jpeg_q45",
        "name": "JPEG Recompression (Q=45)",
        "category": "compression",
        "params": {"quality": 45},
        "fn": lambda img: _apply_jpeg(img, 45),
        "align_cam": True,
        "limitation": "Aggressive compression introduces block artifacts that can affect both authentic and tampered inputs.",
    },
    {
        "id": "resize_75",
        "name": "Down/Up Resize (75%)",
        "category": "resampling",
        "params": {"scale": 0.75},
        "fn": lambda img: _apply_resize(img, 0.75),
        "align_cam": True,
        "limitation": "Resampling smooths fine noise/boundary artifacts.",
    },
    {
        "id": "resize_50",
        "name": "Down/Up Resize (50%)",
        "category": "resampling",
        "params": {"scale": 0.50},
        "fn": lambda img: _apply_resize(img, 0.50),
        "align_cam": True,
        "limitation": "Halving resolution discards micro-splicing cues.",
    },
    {
        "id": "blur_08",
        "name": "Mild Gaussian Blur (σ=0.8)",
        "category": "smoothing",
        "params": {"radius": 0.8},
        "fn": lambda img: _apply_blur(img, 0.8),
        "align_cam": True,
        "limitation": "Tests whether the detector relies on fragile high-frequency edge noise.",
    },
    {
        "id": "blur_15",
        "name": "Gaussian Blur (σ=1.5)",
        "category": "smoothing",
        "params": {"radius": 1.5},
        "fn": lambda img: _apply_blur(img, 1.5),
        "align_cam": True,
        "limitation": "Stronger blur may suppress both true forgery boundaries and false-positive noise.",
    },
    {
        "id": "crop_90",
        "name": "Controlled Center Crop (90%)",
        "category": "geometry",
        "params": {"keep_frac": 0.90},
        "fn": lambda img: _apply_center_crop(img, 0.90),
        "align_cam": False,
        "limitation": "Removes border pixels; if a splice was solely near the frame edge, a prediction shift can be legitimate.",
    },
    {
        "id": "crop_80",
        "name": "Controlled Center Crop (80%)",
        "category": "geometry",
        "params": {"keep_frac": 0.80},
        "fn": lambda img: _apply_center_crop(img, 0.80),
        "align_cam": False,
        "limitation": "Larger crop removes 36% of image area; heatmap alignment is not directly comparable.",
    },
]


def run_cross_examination(
    original_img: Image.Image,
    predict_fn: Callable[[Image.Image, bool], dict[str, Any]],
    detector_name: str,
    model_version: str,
) -> dict[str, Any]:
    """
    Execute controlled perturbations and compute reproducible stability metrics.

    predict_fn(pil_img, want_cam) -> {
        "label": str, "prob": float, "cam": np.ndarray | None
    }
    Stability Score Formula (documented, reproducible):
        classification_stability = 0.60 * consistency_rate
                                 + 0.40 * max(0.0, 1.0 - min(1.0, mean_abs_delta / 0.50))
    """
    baseline = predict_fn(original_img, True)
    base_label = baseline["label"]
    base_prob = float(baseline["prob"])
    base_cam = baseline.get("cam")

    transform_results = []
    consistent_count = 0
    deltas = []
    cam_sims = []
    flips = 0
    failures = 0

    for spec in TRANSFORM_SPECS:
        try:
            t_img = spec["fn"](original_img)
            res = predict_fn(t_img, bool(spec["align_cam"] and base_cam is not None))
            t_label = res["label"]
            t_prob = float(res["prob"])
            delta = t_prob - base_prob
            same_label = t_label == base_label
            if same_label:
                consistent_count += 1
            else:
                flips += 1
            deltas.append(abs(delta))

            loc_sim = None
            if spec["align_cam"] and base_cam is not None and res.get("cam") is not None:
                loc_sim = round(heatmap_similarity(base_cam, res["cam"]), 4)
                cam_sims.append(loc_sim)

            transform_results.append(
                {
                    "id": spec["id"],
                    "name": spec["name"],
                    "category": spec["category"],
                    "params": spec["params"],
                    "status": "completed",
                    "predicted_label": t_label,
                    "prob": round(t_prob, 4),
                    "delta_prob": round(delta, 4),
                    "consistent_with_baseline": same_label,
                    "heatmap_cosine_similarity": loc_sim,
                    "limitation": spec["limitation"],
                }
            )
        except Exception as exc:
            failures += 1
            transform_results.append(
                {
                    "id": spec["id"],
                    "name": spec["name"],
                    "category": spec["category"],
                    "params": spec["params"],
                    "status": "failed",
                    "error": str(exc),
                    "limitation": spec["limitation"],
                }
            )

    n_valid = max(1, len(TRANSFORM_SPECS) - failures)
    consistency_rate = consistent_count / n_valid
    mean_abs_delta = float(np.mean(deltas)) if deltas else 0.0
    max_abs_delta = float(np.max(deltas)) if deltas else 0.0
    stability_score = 0.60 * consistency_rate + 0.40 * max(0.0, 1.0 - min(1.0, mean_abs_delta / 0.50))
    loc_stability = float(np.mean(cam_sims)) if cam_sims else None

    if stability_score >= 0.80:
        band = "high"
    elif stability_score >= 0.60:
        band = "moderate"
    else:
        band = "low"

    summary = (
        f"Under {n_valid} controlled perturbations, {detector_name} maintained its baseline label "
        f"'{base_label}' in {consistent_count}/{n_valid} tests ({consistency_rate * 100:.1f}%, {flips} flip(s)), "
        f"with mean |Δp| = {mean_abs_delta:.3f} (stability score: {stability_score:.3f} [{band}])."
    )

    return {
        "detector_name": detector_name,
        "model_version": model_version,
        "baseline_label": base_label,
        "baseline_prob": round(base_prob, 4),
        "stability_score": round(stability_score, 4),
        "stability_band": band,
        "consistency_rate": round(consistency_rate, 4),
        "mean_abs_delta": round(mean_abs_delta, 4),
        "max_abs_delta": round(max_abs_delta, 4),
        "localization_stability": round(loc_stability, 4) if loc_stability is not None else None,
        "prediction_flips": flips,
        "detection_failures": failures,
        "stability_formula": "0.60 * consistency_rate + 0.40 * max(0, 1 - min(1, mean_abs_delta / 0.50))",
        "summary": summary,
        "transforms": transform_results,
        "limitations": [
            "A stable prediction does NOT prove an image is authentic or truly forged — models can be consistently wrong.",
            "An unstable prediction does NOT prove forgery — legitimate compression/blur can erase subtle visual cues.",
            "Classification stability (label/prob) is reported separately from Grad-CAM attention-map stability.",
            "Cropping transforms can legitimately remove a localized edit near image borders.",
        ],
    }
