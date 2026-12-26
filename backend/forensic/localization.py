"""
TRUEPIXEL V2 — Multi-Signal Manipulation Anomaly Localization.

Combines normalized candidate regions from PixelDNA's four spatial tests
(Noise Residual MAD, Compression ELA, Edge/Sharpness, ORB Copy-Move) into a
single deduplicated bounding-region ranking.

SCIENTIFIC HONESTY:
This module produces `experimental_multi_signal_anomaly_regions` — NOT
supervised pixel-level manipulation segmentation. A supervised localization
network (e.g., TruFor / MVSS-Net) is registered in the Model Registry as
planned/unavailable until validated weights with compatible licensing are
integrated and benchmarked on CASIA 2.0 masks.
"""

from __future__ import annotations

from typing import Any


def _iou(a: dict[str, float], b: dict[str, float]) -> float:
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = ax1 + a["w"], ay1 + a["h"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = bx1 + b["w"], by1 + b["h"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = (a["w"] * a["h"]) + (b["w"] * b["h"]) - inter
    return inter / union if union > 0 else 0.0


def build_candidate_localization(dna_results: list[dict[str, Any]], max_regions: int = 5) -> dict[str, Any]:
    """Merge spatial anomaly boxes across PixelDNA signals with honest provenance."""
    candidates: list[dict[str, Any]] = []
    weights = {
        "copy_move": 1.0,
        "noise": 0.78,
        "compression_ela": 0.72,
        "edge": 0.65,
    }

    for test in dna_results:
        tname = test.get("test_name", "")
        if tname not in weights:
            continue
        for reg in test.get("suspicious_regions") or []:
            score = float(reg.get("peak_intensity", 0.5)) * weights[tname]
            candidates.append({
                "x": round(float(reg.get("x", 0.0)), 4),
                "y": round(float(reg.get("y", 0.0)), 4),
                "w": round(float(reg.get("w", 0.0)), 4),
                "h": round(float(reg.get("h", 0.0)), 4),
                "area_ratio": round(float(reg.get("area_ratio", 0.0)), 4),
                "peak_intensity": round(float(reg.get("peak_intensity", 0.0)), 4),
                "weighted_score": round(score, 4),
                "sources": [tname],
                "support_count": 1,
            })

    # Greedy spatial clustering (merge overlapping boxes with IoU >= 0.30)
    candidates.sort(key=lambda r: r["weighted_score"], reverse=True)
    merged: list[dict[str, Any]] = []
    for c in candidates:
        matched = False
        for m in merged:
            if _iou(c, m) >= 0.30:
                if c["sources"][0] not in m["sources"]:
                    m["sources"].append(c["sources"][0])
                    m["support_count"] = len(m["sources"])
                x1 = min(m["x"], c["x"])
                y1 = min(m["y"], c["y"])
                x2 = max(m["x"] + m["w"], c["x"] + c["w"])
                y2 = max(m["y"] + m["h"], c["y"] + c["h"])
                m["x"], m["y"] = round(x1, 4), round(y1, 4)
                m["w"], m["h"] = round(x2 - x1, 4), round(y2 - y1, 4)
                m["area_ratio"] = round((x2 - x1) * (y2 - y1), 4)
                m["weighted_score"] = round(min(1.0, max(m["weighted_score"], c["weighted_score"]) + 0.12), 4)
                matched = True
                break
        if not matched:
            merged.append(c)

    merged.sort(key=lambda r: (r["support_count"], r["weighted_score"]), reverse=True)
    top = merged[:max_regions]
    return {
        "localization_type": "experimental_multi_signal_anomaly_regions",
        "supervised_segmentation_available": False,
        "supervised_segmentation_note": (
            "No licensed supervised pixel-level manipulation segmentation network (e.g., TruFor/MVSS-Net) "
            "is loaded in this environment. Regions below aggregate heuristic PixelDNA signals only."
        ),
        "confidence_note": (
            "Region scores combine heuristic signal intensities and cross-signal spatial overlap; "
            "they are investigative pointers, NOT calibrated pixel-level forgery probabilities."
        ),
        "heuristic_signals_used": list(weights.keys()),
        "yolo_role": "optional_not_for_ai_detection (YOLO detects objects/faces only, never manipulation)",
        "supervised_segmentation_candidates": [
            {"name": "TruFor", "status": "not_integrated", "reason": "Requires GPU/license review and CASIA 2.0 mask benchmarking"},
            {"name": "MVSS-Net", "status": "not_integrated", "reason": "Requires weight verification and held-out mask evaluation"},
            {"name": "CAT-Net v2", "status": "not_integrated", "reason": "JPEG DCT stream; requires dedicated weight integration"},
        ],
        "region_count": len(top),
        "regions": top,
    }
