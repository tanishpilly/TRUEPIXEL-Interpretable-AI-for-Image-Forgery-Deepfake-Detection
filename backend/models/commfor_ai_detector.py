"""
Primary High-Resolution AI-Generated Image Detector Service: OwensLab CommFor-384 (CVPR 2025, MIT).

Reads weights and validation-only Platt calibration strictly READ-ONLY from
candidate_models/commfor-model-384/ (never modifies the original candidate files).

Exact verified upstream preprocessing (JeongsooP/Community-Forensics dataloader.py & models.py):
  1. EXIF-transpose & convert to RGB
  2. Resize(440, interpolation=BILINEAR)   [short edge -> 440 px]
  3. CenterCrop(384)                       [384x384 center crop]
  4. ToTensor()                            [float32, range 0.0..1.0]
  5. Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
  6. ViT-S/16 forward -> single logit (positive class 1 = AI-generated, 0 = real)
  7. Raw probability = sigmoid(logit)
  8. Validation-only Platt probability = sigmoid(a * logit + b)  [fit strictly on disjoint AIGIBench val]

Three-zone decision band on validation-calibrated Platt P(AI-generated):
  - >= 0.65 -> "ai_generated"
  - <= 0.35 -> "real"
  - 0.35..0.65 -> "inconclusive"

Maintains strict separation from CASIA V2 ForgeryDetector (manipulation) and
CIFAKE ResNet32 (native 32x32 reference AI detector).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torchvision import transforms

from backend.config import (
    COMMFOR_CAL_PATH,
    COMMFOR_TEST_RESULTS_PATH,
    COMMFOR_VAL_RESULTS_PATH,
    COMMFOR_WEIGHTS_PATH,
)

MODEL_VERSION = "commfor-vit-s16-384-cvpr2025-platt-v1"
AI_POS_THRESHOLD = 0.65
AI_NEG_THRESHOLD = 0.35


def _sigmoid(z: float) -> float:
    zc = max(-40.0, min(40.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zc))


class _CommForViT384(nn.Module):
    """Exact replica of JeongsooP/Community-Forensics models.py ViTClassifier (small, 384, patch16)."""

    def __init__(self) -> None:
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False)
        self.vit.head = nn.Linear(in_features=384, out_features=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x)


class CommForAIDetector:
    """Thread-safe inference wrapper for OwensLab/commfor-model-384 (primary high-res AI detector)."""

    def __init__(
        self,
        weights_path: Path = COMMFOR_WEIGHTS_PATH,
        cal_path: Path = COMMFOR_CAL_PATH,
    ) -> None:
        self.weights_path = weights_path
        self.cal_path = cal_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: nn.Module | None = None
        self.arch = "vit_small_patch16_384"
        self.version = MODEL_VERSION
        self.class_names = ["real", "ai_generated"]
        self.platt_a = 1.0
        self.platt_b = 0.0
        self.temperature = 1.0
        self.calibrated = False
        self.calibration_info: dict[str, Any] | None = None
        self.metrics_summary: dict[str, Any] | None = None
        self.loaded = False
        self.load_error: str | None = None

        # Exact verified upstream evaluation transform
        self.transform = transforms.Compose([
            transforms.Resize(440, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(384),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.reload()

    def reload(self) -> None:
        self.loaded = False
        self.model = None
        self.load_error = None
        self.platt_a = 1.0
        self.platt_b = 0.0
        self.temperature = 1.0
        self.calibrated = False
        self.calibration_info = None

        if not self.weights_path.exists():
            self.version = "unavailable_missing_weights"
            self.load_error = (
                f"CommFor-384 weights not found at {self.weights_path}. "
                "No scores will be fabricated."
            )
            return

        try:
            model = _CommForViT384()
            state_dict = load_file(str(self.weights_path))
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
            self.model = model
            self.version = MODEL_VERSION

            if self.cal_path.exists():
                cal = json.loads(self.cal_path.read_text(encoding="utf-8"))
                self.calibration_info = cal
                platt = cal.get("platt_scaling") or {}
                temp = cal.get("temperature_scaling") or {}
                self.platt_a = float(platt.get("a", 1.0))
                self.platt_b = float(platt.get("b", 0.0))
                self.temperature = float(temp.get("T", 1.0))
                self.calibrated = True

            if COMMFOR_TEST_RESULTS_PATH.exists():
                test_data = json.loads(COMMFOR_TEST_RESULTS_PATH.read_text(encoding="utf-8"))
                self.metrics_summary = {
                    "benchmark": "HorizonTEL/AIGIBench (7 unseen subsets, n=98, fixed raw 0.50)",
                    "raw_metrics": test_data.get("models", {}).get("commfor_384", {}).get("metrics_all"),
                    "disjoint_val_available": COMMFOR_VAL_RESULTS_PATH.exists(),
                }

            self.loaded = True
        except Exception as exc:
            self.load_error = f"Failed to load CommFor-384: {exc}"
            self.version = "load_error"

    def status(self) -> dict[str, Any]:
        return {
            "detector_name": "commfor_ai_detector",
            "display_name": "CommFor-384 High-Res AI Detector (CVPR 2025)",
            "role": "primary_highres_ai_detector",
            "dataset": "Community Forensics (multi-generator GANs + diffusion, MIT)",
            "loaded": self.loaded,
            "model_version": self.version,
            "architecture": self.arch if self.loaded else None,
            "input_resolution": "Resize(440 BILINEAR) -> CenterCrop(384x384)",
            "device": str(self.device),
            "checkpoint_path": str(self.weights_path),
            "error": self.load_error,
            "class_names": self.class_names,
            "thresholds": {"real_max": AI_NEG_THRESHOLD, "ai_min": AI_POS_THRESHOLD},
            "calibration": self.calibration_info,
            "metrics_summary": self.metrics_summary,
            "limitations": [
                "Not a universal AI-generated image detector: harder misses remain on Imagen3, CommunityAI, and heavily recompressed social-media images.",
                "Heavy JPEG re-encoding shifts raw logits negative, reducing AI recall even though ROC-AUC remains high (0.964–0.986).",
                "CenterCrop(384) after Resize(440) inspects the central region and omits outer margins on tall/wide aspect ratios.",
                "Small inputs (< 384 px) require upscaling, which can raise false-positive risk.",
                "Separate task from CASIA V2 manipulation detection (splicing/copy-move on real photos).",
            ],
        }

    def predict(self, pil_img: Image.Image) -> dict[str, Any]:
        if not self.loaded or self.model is None:
            return {
                "detector_name": "commfor_ai_detector",
                "model_version": self.version,
                "status": "unavailable",
                "predicted_label": None,
                "score": None,
                "prob": None,
                "raw_score": None,
                "logit": None,
                "calibrated": False,
                "domain_status": "unavailable",
                "probabilities": None,
                "heatmap_path": None,
                "heatmap_type": "none",
                "explanation": self.load_error or "CommFor-384 checkpoint is unavailable.",
                "limitations": ["Model weights unavailable; no prediction was fabricated."],
                "inference_ms": 0.0,
            }

        t0 = time.perf_counter()
        rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
        orig_w, orig_h = rgb.size
        min_dim = min(orig_w, orig_h)
        max_dim = max(orig_w, orig_h)
        aspect_ratio = max_dim / max(1, min_dim)

        if min_dim < 128:
            domain_status = "out_of_domain_upscaled"
        elif min_dim < 384:
            domain_status = "caution_upscaled"
        elif aspect_ratio >= 1.75:
            domain_status = "in_domain_center_crop_note"
        else:
            domain_status = "in_domain"

        x = self.transform(rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = float(self.model(x)[0, 0].item())
        del x

        p_ai_raw = _sigmoid(logit)
        p_ai_cal = _sigmoid(self.platt_a * logit + self.platt_b) if self.calibrated else p_ai_raw
        p_ai_temp = _sigmoid(logit / max(0.1, self.temperature)) if self.calibrated else p_ai_raw

        if p_ai_cal >= AI_POS_THRESHOLD:
            pred_label = "ai_generated"
        elif p_ai_cal <= AI_NEG_THRESHOLD:
            pred_label = "real"
        else:
            pred_label = "inconclusive"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        lims = [
            "Not a universal AI detector; misses can occur on unseen/heavily compressed generators (e.g., Imagen3, CommunityAI, SocialRF).",
            "Heavy JPEG compression lowers raw logits (reduces AI recall while preserving ROC-AUC 0.964–0.986).",
            "Validates AI-generated synthesis vs. real image — independent from post-hoc splicing/copy-move (CASIA V2).",
        ]
        if domain_status == "out_of_domain_upscaled":
            lims.insert(0, f"Out-of-domain low resolution ({orig_w}×{orig_h} px): upscaling to 440 px distorts texture cues; use CIFAKE for ≤64 px.")
        elif domain_status == "caution_upscaled":
            lims.insert(0, f"Resolution caution ({orig_w}×{orig_h} px < 384 px short edge): minor upscaling can increase false-positive risk.")
        elif domain_status == "in_domain_center_crop_note":
            lims.insert(0, f"Aspect ratio {aspect_ratio:.2f}:1 ({orig_w}×{orig_h}): CenterCrop(384) focuses on central content and omits outer edges.")

        cal_note = (
            f"val-Platt P(AI)={p_ai_cal:.3f} (raw sigmoid={p_ai_raw:.3f}, temp-scaled={p_ai_temp:.3f}, logit={logit:+.3f})"
            if self.calibrated
            else f"raw P(AI)={p_ai_raw:.3f} (logit={logit:+.3f})"
        )
        return {
            "detector_name": "commfor_ai_detector",
            "model_version": self.version,
            "status": "completed",
            "predicted_label": pred_label,
            "score": round(p_ai_cal, 4),
            "prob": round(p_ai_cal, 4),
            "raw_score": round(p_ai_raw, 4),
            "temp_scaled_score": round(p_ai_temp, 4),
            "logit": round(logit, 4),
            "calibrated": self.calibrated,
            "domain_status": domain_status,
            "input_size_orig": [orig_w, orig_h],
            "preprocessing": "Resize(440, BILINEAR) -> CenterCrop(384) -> ToTensor -> ImageNet norm -> sigmoid",
            "thresholds": {"real_max": AI_NEG_THRESHOLD, "ai_min": AI_POS_THRESHOLD},
            "probabilities": {
                "real": round(1.0 - p_ai_cal, 4),
                "ai_generated": round(p_ai_cal, 4),
                "raw_real": round(1.0 - p_ai_raw, 4),
                "raw_ai_generated": round(p_ai_raw, 4),
                "temp_ai_generated": round(p_ai_temp, 4),
                "platt_a": round(self.platt_a, 4),
                "platt_b": round(self.platt_b, 4),
                "temperature_T": round(self.temperature, 4),
            },
            "heatmap_path": None,
            "heatmap_type": "none",
            "explanation": (
                f"CommFor-384 (ViT-S/16, CVPR 2025) returned '{pred_label}' — {cal_note}. "
                f"3-zone band: ≤0.35 Real | 0.35–0.65 Inconclusive | ≥0.65 AI-Generated."
            ),
            "limitations": lims,
            "inference_ms": elapsed_ms,
        }
