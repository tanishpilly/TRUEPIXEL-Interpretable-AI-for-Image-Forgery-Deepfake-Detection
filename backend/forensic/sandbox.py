"""
Manipulation Sandbox — Educational Live Demonstration Engine.

Allows users to apply real, controlled image manipulations
(copy-move duplication, region splice/paste, Telea inpainting removal,
and lossy JPEG compression), clearly tagged as `sandbox_generated`.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance


def _norm_box_to_px(box: dict[str, float], w: int, h: int) -> tuple[int, int, int, int]:
    x = max(0.0, min(0.95, float(box.get("x", 0.1))))
    y = max(0.0, min(0.95, float(box.get("y", 0.1))))
    bw = max(0.05, min(1.0 - x, float(box.get("w", 0.22))))
    bh = max(0.05, min(1.0 - y, float(box.get("h", 0.22))))
    x0, y0 = int(round(x * w)), int(round(y * h))
    x1, y1 = min(w, max(x0 + 12, int(round((x + bw) * w)))), min(h, max(y0 + 12, int(round((y + bh) * h))))
    return x0, y0, x1, y1


def apply_sandbox_manipulation(
    src_img: Image.Image,
    operation: str,
    region: dict[str, float] | None = None,
    target: dict[str, float] | None = None,
    quality: int = 35,
    out_path: Path | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Apply a controlled educational manipulation and return (JPEG/PNG bytes, details)."""
    rgb = src_img.convert("RGB")
    W, H = rgb.size
    region = region or {"x": 0.12, "y": 0.18, "w": 0.22, "h": 0.22}
    target = target or {"x": 0.58, "y": 0.48}

    x0, y0, x1, y1 = _norm_box_to_px(region, W, H)
    pw, ph = x1 - x0, y1 - y0
    tx = int(round(max(0.0, min(0.95, float(target.get("x", 0.58)))) * W))
    ty = int(round(max(0.0, min(0.95, float(target.get("y", 0.48)))) * H))
    tx = min(tx, max(0, W - pw))
    ty = min(ty, max(0, H - ph))

    out_img = rgb.copy()
    details: dict[str, Any] = {
        "operation": operation,
        "source_type": "sandbox_generated",
        "source_region": {"x": round(x0 / W, 4), "y": round(y0 / H, 4), "w": round(pw / W, 4), "h": round(ph / H, 4)},
    }

    if operation == "copy_move":
        patch = rgb.crop((x0, y0, x1, y1))
        out_img.paste(patch, (tx, ty))
        details["target_region"] = {"x": round(tx / W, 4), "y": round(ty / H, 4), "w": round(pw / W, 4), "h": round(ph / H, 4)}
        details["description"] = f"Duplicated {pw}x{ph}px region from ({x0},{y0}) to ({tx},{ty})."
    elif operation == "paste_object":
        patch = rgb.crop((x0, y0, x1, y1))
        # Apply slight brightness/contrast & double-compression difference to emulate splicing
        patch = ImageEnhance.Color(patch).enhance(1.35)
        patch = ImageEnhance.Contrast(patch).enhance(1.18)
        pbuf = io.BytesIO()
        patch.save(pbuf, format="JPEG", quality=55)
        pbuf.seek(0)
        patch = Image.open(pbuf).convert("RGB")
        out_img.paste(patch, (tx, ty))
        details["target_region"] = {"x": round(tx / W, 4), "y": round(ty / H, 4), "w": round(pw / W, 4), "h": round(ph / H, 4)}
        details["description"] = f"Spliced color-shifted & recompressed {pw}x{ph}px patch from ({x0},{y0}) onto ({tx},{ty})."
    elif operation == "remove_region":
        arr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[y0:y1, x0:x1] = 255
        inpainted = cv2.inpaint(arr, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        out_img = Image.fromarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB))
        details["description"] = f"Removed {pw}x{ph}px region at ({x0},{y0}) using OpenCV Telea inpainting."
    elif operation == "compress":
        q = max(10, min(95, int(quality)))
        details["jpeg_quality"] = q
        details["description"] = f"Applied lossy JPEG recompression at quality={q}."
        buf = io.BytesIO()
        out_img.save(buf, format="JPEG", quality=q)
        raw = buf.getvalue()
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw)
        return raw, details
    else:
        raise ValueError(f"Unsupported sandbox operation '{operation}'. Choose copy_move, paste_object, remove_region, or compress.")

    buf = io.BytesIO()
    out_img.save(buf, format="JPEG", quality=92)
    raw = buf.getvalue()
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
    return raw, details
