"""Safe image ingestion, hashing, metadata, and provenance extraction."""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from backend.config import ALLOWED_EXTENSIONS, ALLOWED_FORMATS, MAX_UPLOAD_BYTES

try:
    import piexif
    HAS_PIEXIF = True
except Exception:
    HAS_PIEXIF = False

EDITING_SOFTWARE_KEYWORDS = [
    "photoshop", "gimp", "lightroom", "affinity", "canva", "snapseed", "picsart",
    "faceapp", "facetune", "paint.net", "pixelmator", "corel", "illustrator",
    "inkscape", "fotor", "meitu", "blender", "stable diffusion", "comfyui",
    "automatic1111", "midjourney", "dall-e", "dalle", "firefly", "imagen",
    "flux", "novelai", "invokeai", "fooocus",
]

AI_PNG_KEYS = {"parameters", "prompt", "workflow", "negative_prompt", "sd-metadata", "dream", "comment"}


def validate_image_bytes(data: bytes, filename: str) -> tuple[Image.Image, str, str]:
    """Validate file size, extension, magic contents, and decode safely."""
    if not data:
        raise ValueError("Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    ext = Path(filename or "upload.jpg").suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    img = Image.open(io.BytesIO(data))
    fmt = (img.format or "JPEG").upper()
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(f"Unsupported image format '{fmt}'. Allowed: {sorted(ALLOWED_FORMATS)}")

    mime_map = {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "TIFF": "image/tiff",
        "BMP": "image/bmp",
        "WEBP": "image/webp",
    }
    return img, fmt, mime_map.get(fmt, "application/octet-stream")


def load_rgb_image(path: Path) -> Image.Image:
    """Load an image preserving orientation as RGB."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:0{hash_size * hash_size // 4}x}"


def compute_entropy(img: Image.Image) -> float:
    arr = np.asarray(img.convert("L"), dtype=np.uint8)
    hist = np.bincount(arr.flatten(), minlength=256).astype(np.float64)
    probs = hist / max(1.0, hist.sum())
    probs = probs[probs > 0]
    return round(float(-np.sum(probs * np.log2(probs))), 4)


def _safe_str(v: Any, max_len: int = 240) -> str:
    if isinstance(v, bytes):
        try:
            s = v.decode("utf-8", errors="replace")
        except Exception:
            s = f"<{len(v)} bytes>"
    else:
        s = str(v)
    s = s.replace("\x00", "").strip()
    return s[:max_len]


def extract_metadata_and_provenance(raw_bytes: bytes, image_format: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract EXIF, PNG text chunks, XMP editing hints, and C2PA/JUMBF byte markers."""
    exif_dict: dict[str, str] = {}
    png_info: dict[str, str] = {}
    editing_hits: list[str] = []
    ai_chunk_hits: list[str] = []
    has_camera_info = False

    with Image.open(io.BytesIO(raw_bytes)) as img:
        try:
            exif_data = img.getexif()
            if exif_data:
                for tag_id, value in exif_data.items():
                    tag_name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
                    if tag_name in ("MakerNote", "UserComment", "PrintImageMatching"):
                        continue
                    sv = _safe_str(value)
                    if sv:
                        exif_dict[tag_name] = sv
        except Exception:
            pass

        if HAS_PIEXIF and image_format == "JPEG":
            try:
                pe = piexif.load(raw_bytes)
                for ifd in ("0th", "Exif"):
                    for tag_id, val in pe.get(ifd, {}).items():
                        tag_name = piexif.TAGS.get(ifd, {}).get(tag_id, {}).get("name", f"{ifd}_{tag_id}")
                        if tag_name in ("MakerNote", "UserComment"):
                            continue
                        if tag_name not in exif_dict:
                            sv = _safe_str(val)
                            if sv:
                                exif_dict[tag_name] = sv
            except Exception:
                pass

        for k, v in (img.info or {}).items():
            kl = str(k).lower()
            if kl in ("exif", "icc_profile"):
                continue
            sv = _safe_str(v, max_len=300)
            if sv:
                png_info[str(k)] = sv
            if kl in AI_PNG_KEYS:
                ai_chunk_hits.append(str(k))

    # Inspect camera tags
    if any(k in exif_dict for k in ("Make", "Model", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength")):
        has_camera_info = True

    # Scan software/text fields + raw XMP snippet for editing or generator software names
    raw_lower = raw_bytes[:200_000].decode("latin-1", errors="ignore").lower()
    combined_meta = " ".join(list(exif_dict.values()) + list(png_info.values())).lower()
    for kw in EDITING_SOFTWARE_KEYWORDS:
        if kw in combined_meta or f"<xmp:creatortool>{kw}" in raw_lower or (kw in ("photoshop", "adobe", "midjourney", "c2pa", "comfyui") and kw in raw_lower):
            if kw not in editing_hits:
                editing_hits.append(kw)

    # Check raw JUMBF / C2PA marker presence (presence check only — NOT cryptographic signature validation!)
    has_c2pa_marker = (b"c2pa" in raw_bytes[:500_000].lower()) or (b"jumb" in raw_bytes[:500_000].lower() and b"c2pa" in raw_bytes[:500_000].lower())
    has_xmp = b"x:xmpmeta" in raw_bytes[:500_000].lower()

    metadata = {
        "has_exif": bool(exif_dict),
        "exif_tag_count": len(exif_dict),
        "exif": dict(list(exif_dict.items())[:40]),
        "png_or_container_chunks": dict(list(png_info.items())[:20]),
        "has_camera_info": has_camera_info,
        "has_xmp": has_xmp,
        "editing_software_hints": editing_hits,
        "ai_metadata_chunk_keys": ai_chunk_hits,
    }

    provenance = {
        "c2pa_marker_detected": bool(has_c2pa_marker),
        "c2pa_cryptographic_verification": "not_implemented_marker_scan_only",
        "status": "marker_present_unverified" if has_c2pa_marker else "absent",
        "explanation": (
            "A C2PA/JUMBF byte marker was detected in the file container. "
            "TRUEPIXEL performs marker scanning only and does NOT cryptographically validate Content Credentials signatures."
            if has_c2pa_marker
            else "No C2PA Content Credentials marker was detected. Missing provenance information is extremely common "
                 "(social media, messaging apps, screenshots, and web exports routinely strip metadata) and does NOT establish manipulation."
        ),
    }
    return metadata, provenance
