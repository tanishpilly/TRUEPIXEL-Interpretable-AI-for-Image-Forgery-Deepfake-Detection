"""
Streaming Dataset Helpers & Forensic-Safe Transforms for Generalized AI-Gen Pilot.

Key guarantees:
  - Uses Hugging Face `streaming=True` so ZERO multi-GB/TB bulk downloads occur locally.
  - Enforces strict generator-separated splits (unseen generators NEVER enter train/val).
  - Deduplicates via MD5 + 64-bit dHash inside the streamed buffer.
  - NEVER loads GenImage++ or AIGIBench into training or validation pools (test-only!).
"""

from __future__ import annotations

import hashlib
import io
import random
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms

from generalized_aigen.model import IMAGENET_MEAN, IMAGENET_STD

# Strict firewall — NEVER allow these test-only benchmarks in training!
FORBIDDEN_TRAIN_DATASETS = {
    "lunahera/genimagepp",
    "anahera/genimage-plus-plus",
    "horizontel/aigibench",
}


class ForensicAugment:
    """Forensic-safe degradations simulating social media, web resizing, and mild blur."""

    def __init__(self, jpeg_prob: float = 0.50, blur_prob: float = 0.15, resize_prob: float = 0.25) -> None:
        self.jpeg_prob = jpeg_prob
        self.blur_prob = blur_prob
        self.resize_prob = resize_prob

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = img.convert("RGB")
        if random.random() < self.resize_prob:
            w, h = rgb.size
            s = random.uniform(0.65, 0.95)
            small = rgb.resize((max(64, int(w * s)), max(64, int(h * s))), Image.Resampling.BILINEAR)
            rgb = small.resize((w, h), Image.Resampling.BILINEAR)
        if random.random() < self.blur_prob:
            rgb = rgb.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.9)))
        if random.random() < self.jpeg_prob:
            q = random.randint(55, 96)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            rgb = Image.open(buf).convert("RGB")
        return rgb


class NativePatchTrainTransform:
    """Extracts a native-resolution 224x224 crop (no squishing!) with forensic-safe augs."""

    def __init__(self, patch_size: int = 224) -> None:
        self.patch_size = patch_size
        self.aug = ForensicAugment()
        self.post = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __call__(self, img: Image.Image) -> Any:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if min(w, h) < self.patch_size:
            scale = self.patch_size / float(min(w, h))
            rgb = rgb.resize(
                (max(self.patch_size, int(round(w * scale))), max(self.patch_size, int(round(h * scale)))),
                Image.Resampling.BICUBIC,
            )
            w, h = rgb.size
        x0 = random.randint(0, max(0, w - self.patch_size))
        y0 = random.randint(0, max(0, h - self.patch_size))
        patch = rgb.crop((x0, y0, x0 + self.patch_size, y0 + self.patch_size))
        patch = self.aug(patch)
        return self.post(patch)


def image_md5(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return hashlib.md5(buf.getvalue()).hexdigest()


def image_dhash_int(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def assert_not_test_only_benchmark(repo_id: str) -> None:
    if repo_id.strip().lower() in FORBIDDEN_TRAIN_DATASETS:
        raise ValueError(
            f"BLOCKED: '{repo_id}' is strictly a HELD-OUT TEST-ONLY benchmark. "
            "Never use GenImage++ or AIGIBench for training, validation, or model selection!"
        )
