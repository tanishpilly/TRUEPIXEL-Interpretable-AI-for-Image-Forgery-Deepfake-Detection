"""
PixelDNA — Multi-Source Digital Image Forensic Analysis Engine.

Six independent, traceable forensic examinations:
  A. Noise Analysis (regional high-pass residual / MAD inconsistency)
  B. Compression Analysis (Error Level Analysis at Q90/Q75 + JPEG blockiness)
  C. Metadata Analysis (EXIF, editing signatures, PNG AI chunks)
  D. Edge Analysis (Canny/Sobel boundaries + regional sharpness inconsistency)
  E. Copy-Move Analysis (ORB keypoint matching + spatial displacement clustering)
  F. Image Integrity (SHA-256, dHash, entropy, C2PA marker check)

All signal scores are experimental forensic indicators in [0, 1],
NOT calibrated probabilities of forgery.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from backend.forensic.image_io import compute_dhash, compute_entropy, compute_sha256


def _indicator_level(score: float | None) -> str:
    if score is None:
        return "info"
    if score >= 0.65:
        return "elevated"
    if score >= 0.38:
        return "moderate"
    return "low"


def _save_heatmap_overlay(
    rgb: np.ndarray,
    heat_norm: np.ndarray,
    out_path: Path,
    colormap: int = cv2.COLORMAP_TURBO,
    alpha: float = 0.52,
) -> None:
    heat_u8 = np.clip(heat_norm * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_u8, colormap)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb, 1.0 - alpha, colored_rgb, alpha, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blended).save(out_path, format="PNG")


def _extract_top_regions(heat_norm: np.ndarray, threshold: float = 0.65, max_regions: int = 3) -> list[dict[str, float]]:
    h, w = heat_norm.shape[:2]
    mask = (heat_norm >= threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    min_area = h * w * 0.008
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_area:
            continue
        roi = heat_norm[y : y + bh, x : x + bw]
        regions.append(
            {
                "x": round(x / w, 4),
                "y": round(y / h, 4),
                "w": round(bw / w, 4),
                "h": round(bh / h, 4),
                "peak_intensity": round(float(roi.max()), 4),
                "mean_intensity": round(float(roi.mean()), 4),
                "area_ratio": round(float(area / (h * w)), 4),
            }
        )
    regions.sort(key=lambda r: (r["peak_intensity"] * 0.6 + r["mean_intensity"] * 0.4), reverse=True)
    return regions[:max_regions]


def run_noise_analysis(rgb: np.ndarray, out_dir: Path) -> dict[str, Any]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    # High-pass noise residual via median/Gaussian subtraction
    denoised = cv2.GaussianBlur(gray, (5, 5), 1.0)
    residual = gray - denoised

    # Compute local MAD-based noise estimate on a grid
    grid_n = 16
    bh = max(8, h // grid_n)
    bw = max(8, w // grid_n)
    rows = max(1, h // bh)
    cols = max(1, w // bw)

    sigma_grid = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            patch = residual[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            med = np.median(patch)
            mad = np.median(np.abs(patch - med))
            sigma_grid[r, c] = float(mad * 1.4826)

    flat = sigma_grid.flatten()
    global_med = float(np.median(flat)) + 1e-6
    global_mad = float(np.median(np.abs(flat - global_med)) * 1.4826) + 1e-4
    z_grid = np.abs(sigma_grid - global_med) / global_mad
    cv_val = float(np.std(flat) / (np.mean(flat) + 1e-6))

    # Build smooth anomaly heatmap
    heat = cv2.resize(np.clip(z_grid / 4.5, 0.0, 1.0), (w, h), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0.0, 1.0)
    out_path = out_dir / "pixel_dna_noise.png"
    _save_heatmap_overlay(rgb, heat, out_path, colormap=cv2.COLORMAP_INFERNO, alpha=0.55)

    outlier_frac = float(np.mean(z_grid > 2.5))
    max_z = float(np.max(z_grid))
    # Experimental anomaly score combining outlier fraction and noise coefficient of variation
    score = float(np.clip(0.55 * min(1.0, outlier_frac / 0.25) + 0.45 * min(1.0, max(0.0, cv_val - 0.35) / 0.9), 0.0, 1.0))
    regions = _extract_top_regions(heat, threshold=0.62)

    level = _indicator_level(score)
    summary = (
        f"Regional noise residual variance shows {level} inconsistency "
        f"(outlier blocks: {outlier_frac * 100:.1f}%, max z-score: {max_z:.2f}, CV: {cv_val:.2f})."
    )
    return {
        "test_name": "noise",
        "status": "completed",
        "signal_score": round(score, 4),
        "indicator_level": level,
        "summary": summary,
        "metrics": {
            "median_noise_sigma": round(global_med, 4),
            "noise_cv": round(cv_val, 4),
            "outlier_block_fraction": round(outlier_frac, 4),
            "max_block_zscore": round(max_z, 4),
            "grid_shape": [rows, cols],
        },
        "overlay_path": str(out_path),
        "map_type": "experimental_anomaly_map",
        "suspicious_regions": regions,
        "limitations": [
            "Smooth skies, walls, and heavily compressed textures naturally exhibit different noise levels from textured foregrounds.",
            "Social media resizing and denoising filters suppress authentic camera sensor noise (PRNU).",
            "Map highlights statistical residual anomalies only, not guaranteed proof of splicing.",
        ],
    }


def run_compression_ela_analysis(rgb: np.ndarray, img_format: str, out_dir: Path) -> dict[str, Any]:
    pil_img = Image.fromarray(rgb)
    h, w = rgb.shape[:2]

    def _ela_at(quality: int) -> np.ndarray:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        recomp = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
        diff = np.abs(rgb.astype(np.float32) - recomp)
        return diff.mean(axis=2)

    ela_90 = _ela_at(90)
    ela_75 = _ela_at(75)

    p99 = float(np.percentile(ela_90, 99.5)) + 1e-6
    heat_norm = np.clip(ela_90 / max(p99, 12.0), 0.0, 1.0)
    # Mild smoothing so hot patches stand out clearly
    heat_smooth = cv2.GaussianBlur(heat_norm, (9, 9), 0)
    heat_smooth = np.clip(heat_smooth / max(float(heat_smooth.max()), 1e-6), 0.0, 1.0) if heat_smooth.max() > 0.2 else heat_smooth

    out_path = out_dir / "pixel_dna_ela.png"
    _save_heatmap_overlay(rgb, heat_smooth, out_path, colormap=cv2.COLORMAP_JET, alpha=0.55)

    # Regional ELA inconsistency
    bh, bw = max(8, h // 12), max(8, w // 12)
    block_means = []
    for r in range(0, h - bh + 1, bh):
        for c in range(0, w - bw + 1, bw):
            block_means.append(float(ela_90[r : r + bh, c : c + bw].mean()))
    bm = np.array(block_means, dtype=np.float32)
    bm_mean = float(bm.mean()) + 1e-6
    bm_std = float(bm.std())
    ela_cv = bm_std / bm_mean
    high_ratio = float(np.mean(bm > (bm_mean + 2.0 * bm_std))) if bm_std > 0 else 0.0

    # JPEG 8x8 blockiness estimate
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dh = np.abs(np.diff(gray, axis=1))
    dv = np.abs(np.diff(gray, axis=0))
    b_cols = dh[:, 7::8].mean() if dh.shape[1] >= 8 else 0.0
    nb_cols = np.delete(dh, np.arange(7, dh.shape[1], 8), axis=1).mean() if dh.shape[1] >= 9 else 1e-6
    b_rows = dv[7::8, :].mean() if dv.shape[0] >= 8 else 0.0
    nb_rows = np.delete(dv, np.arange(7, dv.shape[0], 8), axis=0).mean() if dv.shape[0] >= 9 else 1e-6
    blockiness_ratio = float(0.5 * (b_cols / (nb_cols + 1e-6) + b_rows / (nb_rows + 1e-6)))

    is_lossless_source = img_format in {"PNG", "BMP", "TIFF"}
    raw_score = float(np.clip(0.5 * min(1.0, max(0.0, ela_cv - 0.35) / 0.85) + 0.3 * min(1.0, high_ratio / 0.12) + 0.2 * min(1.0, max(0.0, blockiness_ratio - 1.05) / 0.45), 0.0, 1.0))
    # Dampen score when input format is lossless because ELA assumes JPEG history
    score = raw_score * 0.6 if is_lossless_source else raw_score
    level = _indicator_level(score)
    regions = _extract_top_regions(heat_smooth, threshold=0.68)

    caveat = " (Note: lossless source format reduces ELA reliability.)" if is_lossless_source else ""
    summary = (
        f"Error Level Analysis (Q=90) detected {level} regional compression variance "
        f"(CV: {ela_cv:.2f}, high-error blocks: {high_ratio * 100:.1f}%, 8x8 blockiness: {blockiness_ratio:.2f}).{caveat}"
    )
    return {
        "test_name": "compression_ela",
        "status": "completed",
        "signal_score": round(score, 4),
        "indicator_level": level,
        "summary": summary,
        "metrics": {
            "source_format": img_format,
            "is_lossless_source": is_lossless_source,
            "ela_q90_mean": round(float(ela_90.mean()), 4),
            "ela_q75_mean": round(float(ela_75.mean()), 4),
            "ela_block_cv": round(ela_cv, 4),
            "high_error_block_fraction": round(high_ratio, 4),
            "jpeg_blockiness_ratio": round(blockiness_ratio, 4),
        },
        "overlay_path": str(out_path),
        "map_type": "experimental_anomaly_map",
        "suspicious_regions": regions,
        "limitations": [
            "ELA highlights differences in JPEG error levels; high-contrast edges and saturated colors naturally produce brighter ELA.",
            "Re-saving an entire forged image multiple times equalizes error levels and masks splicing.",
            "For lossless PNG/TIFF/BMP inputs, ELA does not reflect prior lossy compression history.",
        ],
    }


def run_metadata_analysis(metadata: dict[str, Any], provenance: dict[str, Any]) -> dict[str, Any]:
    edits = metadata.get("editing_software_hints", [])
    ai_chunks = metadata.get("ai_metadata_chunk_keys", [])
    has_exif = metadata.get("has_exif", False)

    if ai_chunks:
        score = 0.80
        level = "elevated"
        summary = f"Container includes AI-generation metadata keys: {', '.join(ai_chunks)}."
    elif edits:
        score = 0.52
        level = "moderate"
        summary = f"Metadata references editing/creative software keywords: {', '.join(edits)}."
    elif has_exif:
        score = 0.12
        level = "low"
        summary = f"Found {metadata.get('exif_tag_count', 0)} EXIF tags with no recognized editing software signature."
    else:
        score = None
        level = "info"
        summary = "No EXIF metadata present. Missing metadata is neutral and is NOT proof of manipulation."

    return {
        "test_name": "metadata",
        "status": "completed",
        "signal_score": round(score, 4) if score is not None else None,
        "indicator_level": level,
        "summary": summary,
        "metrics": {
            "has_exif": has_exif,
            "exif_tag_count": metadata.get("exif_tag_count", 0),
            "has_camera_info": metadata.get("has_camera_info", False),
            "has_xmp": metadata.get("has_xmp", False),
            "editing_software_hints": edits,
            "ai_metadata_chunk_keys": ai_chunks,
            "c2pa_marker_detected": provenance.get("c2pa_marker_detected", False),
        },
        "overlay_path": None,
        "map_type": "none",
        "suspicious_regions": [],
        "limitations": [
            "EXIF metadata is trivially stripped by messaging apps/social media or forged/edited by software.",
            "Absence of camera EXIF or C2PA markers MUST NOT be treated as evidence of forgery.",
            "C2PA check is currently a container byte-marker scan, not cryptographic certificate validation.",
        ],
    }


def run_edge_analysis(rgb: np.ndarray, out_dir: Path) -> dict[str, Any]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sobelx ** 2 + sobely ** 2)
    edges = cv2.Canny(gray, 80, 180)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))

    # Regional sharpness inconsistency (spliced foregrounds often differ in blur/sharpness)
    rows, cols = 12, 12
    bh, bw = max(8, h // rows), max(8, w // cols)
    sharp_grid = np.zeros((max(1, h // bh), max(1, w // bw)), dtype=np.float32)
    for r in range(sharp_grid.shape[0]):
        for c in range(sharp_grid.shape[1]):
            patch = lap[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            sharp_grid[r, c] = float(patch.mean())

    sf = sharp_grid.flatten()
    med_s = float(np.median(sf)) + 1e-6
    mad_s = float(np.median(np.abs(sf - med_s)) * 1.4826) + 1e-4
    z_s = np.abs(sharp_grid - med_s) / mad_s
    z_map = cv2.resize(np.clip(z_s / 4.5, 0.0, 1.0), (w, h), interpolation=cv2.INTER_CUBIC)

    # Combine cyan Canny edge contour with sharpness transition heatmap
    edge_rgb = np.zeros_like(rgb)
    edge_rgb[edges > 0] = [0, 238, 255]
    heat_colored = cv2.cvtColor(
        cv2.applyColorMap(np.clip(z_map * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_PLASMA),
        cv2.COLOR_BGR2RGB,
    )
    blended = cv2.addWeighted(rgb, 0.35, heat_colored, 0.45, 0)
    blended[edges > 0] = (0.4 * blended[edges > 0] + 0.6 * edge_rgb[edges > 0]).astype(np.uint8)
    out_path = out_dir / "pixel_dna_edge.png"
    Image.fromarray(blended).save(out_path, format="PNG")

    edge_density = float(np.mean(edges > 0))
    sharp_outlier_frac = float(np.mean(z_s > 2.8))
    max_sharp_z = float(np.max(z_s))
    score = float(np.clip(0.6 * min(1.0, sharp_outlier_frac / 0.20) + 0.4 * min(1.0, max(0.0, max_sharp_z - 2.5) / 5.5), 0.0, 1.0))
    level = _indicator_level(score)
    regions = _extract_top_regions(z_map, threshold=0.65)

    return {
        "test_name": "edge",
        "status": "completed",
        "signal_score": round(score, 4),
        "indicator_level": level,
        "summary": (
            f"Edge and local sharpness analysis found {level} transition variance "
            f"(edge density: {edge_density * 100:.1f}%, sharpness outlier blocks: {sharp_outlier_frac * 100:.1f}%)."
        ),
        "metrics": {
            "canny_edge_density": round(edge_density, 4),
            "mean_sobel_gradient": round(float(mag.mean()), 4),
            "median_laplacian_sharpness": round(med_s, 4),
            "sharpness_outlier_fraction": round(sharp_outlier_frac, 4),
            "max_sharpness_zscore": round(max_sharp_z, 4),
        },
        "overlay_path": str(out_path),
        "map_type": "edge_map",
        "suspicious_regions": regions,
        "limitations": [
            "Natural depth-of-field (bokeh) and motion blur create strong sharpness contrasts between foreground and background.",
            "Feathered or AI-blended composites may show smooth transitions without sharp edge anomalies.",
        ],
    }


def run_copy_move_analysis(rgb: np.ndarray, out_dir: Path) -> dict[str, Any]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    min_dist = max(24.0, min(h, w) * 0.07)

    orb = cv2.ORB_create(nfeatures=1200, scaleFactor=1.2, nlevels=8)
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    matches_kept: list[tuple[tuple[int, int], tuple[int, int]]] = []
    if descriptors is not None and len(keypoints) >= 12:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = bf.knnMatch(descriptors, descriptors, k=4)
        for m_list in knn:
            # Skip self-match (first match at distance ~0 to same index)
            candidates = [m for m in m_list if m.queryIdx != m.trainIdx]
            if len(candidates) < 2:
                continue
            best, second = candidates[0], candidates[1]
            # Lowe's ratio test + low Hamming distance + minimum spatial separation
            if best.distance < 34 and best.distance < 0.78 * second.distance:
                p1 = keypoints[best.queryIdx].pt
                p2 = keypoints[best.trainIdx].pt
                dist = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
                if dist >= min_dist:
                    # Deduplicate unordered pair
                    a = (int(round(p1[0])), int(round(p1[1])))
                    b = (int(round(p2[0])), int(round(p2[1])))
                    if (b, a) not in matches_kept:
                        matches_kept.append((a, b))

    # Cluster displacement vectors (quantized to 12px bins) to isolate coherent cloned regions
    bins: dict[tuple[int, int], list[tuple[tuple[int, int], tuple[int, int]]]] = {}
    for a, b in matches_kept:
        dx, dy = b[0] - a[0], b[1] - a[1]
        if dx < 0 or (dx == 0 and dy < 0):
            dx, dy = -dx, -dy
        key = (dx // 14, dy // 14)
        bins.setdefault(key, []).append((a, b))

    dominant_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    largest_cluster = 0
    for pairs in bins.values():
        if len(pairs) >= 4:
            dominant_pairs.extend(pairs)
            largest_cluster = max(largest_cluster, len(pairs))

    # Render overlay visualization
    vis = rgb.copy()
    for a, b in dominant_pairs[:80]:
        cv2.line(vis, a, b, (0, 238, 255), 2, cv2.LINE_AA)
        cv2.circle(vis, a, 5, (168, 85, 247), -1, cv2.LINE_AA)
        cv2.circle(vis, b, 5, (236, 72, 153), -1, cv2.LINE_AA)

    suspicious_regions: list[dict[str, float]] = []
    if len(dominant_pairs) >= 4:
        pts_a = np.array([p[0] for p in dominant_pairs], dtype=np.int32)
        pts_b = np.array([p[1] for p in dominant_pairs], dtype=np.int32)
        for pts, color in ((pts_a, (168, 85, 247)), (pts_b, (236, 72, 153))):
            x, y, bw, bh = cv2.boundingRect(pts)
            pad = 12
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
            suspicious_regions.append(
                {
                    "x": round(x0 / w, 4),
                    "y": round(y0 / h, 4),
                    "w": round((x1 - x0) / w, 4),
                    "h": round((y1 - y0) / h, 4),
                    "peak_intensity": round(min(1.0, largest_cluster / 16.0), 4),
                    "mean_intensity": round(min(1.0, len(dominant_pairs) / 24.0), 4),
                    "area_ratio": round(float(((x1 - x0) * (y1 - y0)) / (w * h)), 4),
                }
            )
    else:
        # Subtle muted tint so viewer shows completed scan
        vis = cv2.addWeighted(rgb, 0.92, np.zeros_like(rgb), 0.08, 0)

    out_path = out_dir / "pixel_dna_copymove.png"
    Image.fromarray(vis).save(out_path, format="PNG")

    score = float(np.clip(largest_cluster / 18.0 if largest_cluster >= 4 else len(matches_kept) * 0.025, 0.0, 1.0))
    level = _indicator_level(score)
    summary = (
        f"ORB displacement-clustered copy-move scan detected {len(dominant_pairs)} coherent matched pairs "
        f"(largest vector cluster: {largest_cluster}, raw separated matches: {len(matches_kept)})."
    )
    return {
        "test_name": "copy_move",
        "status": "completed",
        "signal_score": round(score, 4),
        "indicator_level": level,
        "summary": summary,
        "metrics": {
            "orb_keypoints": len(keypoints),
            "raw_separated_matches": len(matches_kept),
            "coherent_cluster_pairs": len(dominant_pairs),
            "largest_displacement_cluster": largest_cluster,
            "min_distance_px": round(min_dist, 1),
        },
        "overlay_path": str(out_path),
        "map_type": "copy_move_match_map",
        "suspicious_regions": suspicious_regions,
        "limitations": [
            "Repetitive natural textures (tiles, fences, windows, foliage) frequently trigger false-positive matches.",
            "This ORB keypoint method does NOT guarantee detection of small, smooth, heavily scaled, rotated, or post-processed clones.",
        ],
    }


def run_integrity_analysis(
    raw_bytes: bytes,
    pil_img: Image.Image,
    img_format: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    sha256 = compute_sha256(raw_bytes)
    dhash = compute_dhash(pil_img)
    entropy = compute_entropy(pil_img)
    return {
        "test_name": "integrity",
        "status": "completed",
        "signal_score": None,
        "indicator_level": "info",
        "summary": f"SHA-256 fingerprint generated ({sha256[:16]}…). Original bytes preserved unmodified. Entropy: {entropy:.2f} bits/px.",
        "metrics": {
            "sha256": sha256,
            "dhash": dhash,
            "format": img_format,
            "width": pil_img.size[0],
            "height": pil_img.size[1],
            "file_size_bytes": len(raw_bytes),
            "shannon_entropy": entropy,
            "c2pa_status": provenance.get("status", "absent"),
        },
        "overlay_path": None,
        "map_type": "none",
        "suspicious_regions": [],
        "limitations": [
            "SHA-256 confirms byte-exact integrity from ingestion onward, not whether the image was authentic prior to upload.",
        ],
    }


def run_full_pixel_dna(
    raw_bytes: bytes,
    image_path: Path,
    img_format: str,
    metadata: dict[str, Any],
    provenance: dict[str, Any],
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Run all six independent PixelDNA forensic tests and return traceable result dicts."""
    pil_img = Image.open(image_path).convert("RGB")
    # Downscale very large images for fast forensic analysis while preserving original on disk
    max_side = 1024
    w, h = pil_img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        work_img = pil_img.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.LANCZOS)
    else:
        work_img = pil_img
    rgb = np.asarray(work_img, dtype=np.uint8)

    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        run_noise_analysis(rgb, out_dir),
        run_compression_ela_analysis(rgb, img_format, out_dir),
        run_metadata_analysis(metadata, provenance),
        run_edge_analysis(rgb, out_dir),
        run_copy_move_analysis(rgb, out_dir),
        run_integrity_analysis(raw_bytes, pil_img, img_format, provenance),
    ]
