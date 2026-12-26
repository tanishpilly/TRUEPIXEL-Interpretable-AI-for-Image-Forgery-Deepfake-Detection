"""
TRUEPIXEL — Generalized AI-Generated Image Detector Models (Isolated Candidate Package).

Contains BOTH:
  1. SingleCropEffNetB0  (simpler baseline — single 224x224 center/random native crop)
  2. MultiPatchEffNetB0  (proposed candidate — N native 224x224 non-squished patches
                          with mean-logit aggregation and inter-patch variance uncertainty)

Does NOT modify any existing TRUEPIXEL backend, CIFAKE, or CASIA files.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_effnet_b0_binary(pretrained: bool = True, dropout: float = 0.35) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_f = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_f, 2))
    return model


def extract_native_patches(
    img: Image.Image,
    patch_size: int = 224,
    num_patches: int = 5,
) -> tuple[list[Image.Image], str]:
    """
    Extract native-resolution non-squished patches preserving aspect ratio & micro-textures.

    Returns (patches, domain_status):
      - max(W, H) <= 64  -> 'out_of_domain_tiny' (route to CIFAKE instead!)
      - min(W, H) < 224  -> 'low_resolution' (gentle aspect-preserving upscale so short edge == 224)
      - min(W, H) >= 224 -> 'in_domain' (pure native pixel patches, zero interpolation!)
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) <= 64:
        domain = "out_of_domain_tiny"
        rgb = rgb.resize((patch_size, patch_size), Image.Resampling.BILINEAR)
        return [rgb], domain

    if min(w, h) < patch_size:
        domain = "low_resolution"
        scale = patch_size / float(min(w, h))
        rgb = rgb.resize((max(patch_size, int(round(w * scale))), max(patch_size, int(round(h * scale)))), Image.Resampling.BICUBIC)
        w, h = rgb.size
    else:
        domain = "in_domain"

    if num_patches <= 1 or (w == patch_size and h == patch_size):
        x0 = (w - patch_size) // 2
        y0 = (h - patch_size) // 2
        return [rgb.crop((x0, y0, x0 + patch_size, y0 + patch_size))], domain

    # 5 deterministic well-spaced patches: center + 4 corners (handles portrait & landscape cleanly!)
    coords = [
        ((w - patch_size) // 2, (h - patch_size) // 2),  # center
        (0, 0),                                           # top-left
        (w - patch_size, 0),                              # top-right
        (0, h - patch_size),                              # bottom-left
        (w - patch_size, h - patch_size),                 # bottom-right
    ]
    if num_patches > 5:
        # Add edge midpoints if caller asks for >5
        coords.extend([
            ((w - patch_size) // 2, 0),
            ((w - patch_size) // 2, h - patch_size),
            (0, (h - patch_size) // 2),
            (w - patch_size, (h - patch_size) // 2),
        ])
    patches = [rgb.crop((x, y, x + patch_size, y + patch_size)) for x, y in coords[:num_patches]]
    return patches, domain


class SingleCropEffNetB0(nn.Module):
    """Baseline: single native 224x224 center crop during eval."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.35) -> None:
        super().__init__()
        self.backbone = build_effnet_b0_binary(pretrained=pretrained, dropout=dropout)
        self.eval_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    @torch.no_grad()
    def predict_pil(self, img: Image.Image, device: torch.device, temperature: float = 1.0) -> dict[str, Any]:
        patches, domain = extract_native_patches(img, patch_size=224, num_patches=1)
        x = self.eval_tf(patches[0]).unsqueeze(0).to(device)
        logits = self.forward(x)[0]
        raw_p = float(torch.softmax(logits, dim=0)[1].item())
        cal_p = float(torch.softmax(logits / max(0.1, temperature), dim=0)[1].item())
        return {
            "raw_score": round(raw_p, 4),
            "calibrated_score": round(cal_p, 4),
            "domain_status": domain,
            "num_patches": 1,
            "patch_scores": [round(cal_p, 4)],
            "patch_std": 0.0,
            "predicted_label": "ai_generated" if cal_p >= 0.5 else "real",
        }


class MultiPatchEffNetB0(nn.Module):
    """
    Proposed Candidate: Multi-Patch Native-Resolution EfficientNet-B0.

    Trained patch-wise on native 224x224 crops; evaluates N deterministic patches
    and aggregates via mean logits (robust to single smooth sky/text patches)
    while reporting inter-patch probability std as an explicit uncertainty signal.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.35, num_patches: int = 5) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.backbone = build_effnet_b0_binary(pretrained=pretrained, dropout=dropout)
        self.eval_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    @torch.no_grad()
    def predict_pil(self, img: Image.Image, device: torch.device, temperature: float = 1.0) -> dict[str, Any]:
        patches, domain = extract_native_patches(img, patch_size=224, num_patches=self.num_patches)
        batch = torch.stack([self.eval_tf(p) for p in patches], dim=0).to(device)
        patch_logits = self.forward(batch)  # [N, 2]
        mean_logits = patch_logits.mean(dim=0)

        t = max(0.1, temperature)
        patch_probs = torch.softmax(patch_logits / t, dim=1)[:, 1].cpu().numpy()
        raw_p = float(torch.softmax(mean_logits, dim=0)[1].item())
        cal_p = float(torch.softmax(mean_logits / t, dim=0)[1].item())
        return {
            "raw_score": round(raw_p, 4),
            "calibrated_score": round(cal_p, 4),
            "domain_status": domain,
            "num_patches": len(patches),
            "patch_scores": [round(float(p), 4) for p in patch_probs.tolist()],
            "patch_std": round(float(np.std(patch_probs)), 4),
            "predicted_label": "ai_generated" if cal_p >= 0.5 else "real",
        }
