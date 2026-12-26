"""
Independent AIGeneratedDetector Service (CIFAKE — Real vs AI-Generated, native 32x32).

Maintains strict separation from CASIA ForgeryDetector.
Loads trained CifakeResNet32 checkpoint from trained_models/cifake_aigen_best.pt
along with validation-only Temperature Scaling if available.
Explicitly warns when high-resolution uploads are downscaled to 32x32.
Never falls back to CASIA or fabricates scores when weights are missing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from backend.config import AIGEN_METRICS_PATH, AIGEN_MODEL_PATH, AIGEN_TEMP_CAL_PATH
from backend.models.cifake_arch import CifakeResNet32


class AIGeneratedDetector:
    """Thread-safe inference wrapper for CIFAKE native 32x32 AI-generated image detector."""

    def __init__(
        self,
        model_path: Path = AIGEN_MODEL_PATH,
        metrics_path: Path = AIGEN_METRICS_PATH,
        temp_cal_path: Path = AIGEN_TEMP_CAL_PATH,
    ) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.temp_cal_path = temp_cal_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: nn.Module | None = None
        self.arch: str | None = None
        self.img_size: int = 32
        self.version: str = "unavailable_missing_weights"
        self.class_names: list[str] = ["real", "ai_generated"]
        self.norm_mean: list[float] = [0.5, 0.5, 0.5]
        self.norm_std: list[float] = [0.25, 0.25, 0.25]
        self.temperature: float = 1.0
        self.calibration_info: dict[str, Any] | None = None
        self.metrics: dict[str, Any] = {}
        self.loaded: bool = False
        self.load_error: str | None = None
        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std),
        ])
        self.reload()

    def reload(self) -> None:
        self.loaded = False
        self.model = None
        self.load_error = None
        self.temperature = 1.0
        self.calibration_info = None

        if not self.model_path.exists():
            self.version = "unavailable_missing_weights"
            self.load_error = (
                f"CIFAKE checkpoint not found at {self.model_path}. "
                "Run scripts/train_cifake_aigen.py first. TRUEPIXEL never uses CASIA as a substitute."
            )
            return

        try:
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
            self.arch = ckpt.get("arch", "cifake_resnet32")
            self.img_size = int(ckpt.get("img_size", 32))
            self.class_names = ckpt.get("class_names", ["real", "ai_generated"])
            self.version = ckpt.get("model_version", "cifake-resnet32-v1")
            self.norm_mean = ckpt.get("norm_mean", [0.5, 0.5, 0.5])
            self.norm_std = ckpt.get("norm_std", [0.25, 0.25, 0.25])
            base_channels = int(ckpt.get("base_channels", 32))

            model = CifakeResNet32(num_classes=len(self.class_names), base_channels=base_channels, dropout=0.15)
            model.load_state_dict(ckpt["state_dict"])
            model.to(self.device)
            model.eval()
            self.model = model

            self.transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.norm_mean, std=self.norm_std),
            ])

            if self.metrics_path.exists():
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if self.temp_cal_path.exists():
                self.calibration_info = json.loads(self.temp_cal_path.read_text(encoding="utf-8"))
                self.temperature = float(self.calibration_info.get("temperature_T", 1.0))

            self.loaded = True
        except Exception as exc:
            self.load_error = f"Failed to load CIFAKE checkpoint: {exc}"
            self.version = "load_error"

    def status(self) -> dict[str, Any]:
        return {
            "detector_name": "ai_generated_detector",
            "display_name": "CIFAKE AI-Generated Detector (32×32)",
            "dataset": "CIFAKE (CIFAR-10 vs Stable Diffusion v1.4)",
            "loaded": self.loaded,
            "model_version": self.version,
            "architecture": self.arch if self.loaded else None,
            "input_resolution": f"{self.img_size}x{self.img_size}",
            "device": str(self.device),
            "checkpoint_path": str(self.model_path),
            "error": self.load_error,
            "class_names": self.class_names,
            "metrics_summary": self.metrics.get("test_metrics") if self.metrics else None,
            "calibration": self.calibration_info,
            "dataset_info": self.metrics.get("dataset_split") if self.metrics else None,
            "trained_at": self.metrics.get("trained_at") if self.metrics else None,
            "limitations": [
                "Trained exclusively on 32x32 CIFAKE images (CIFAR-10 real vs Stable Diffusion v1.4 fake).",
                "Does NOT generalize to modern high-resolution generators (Midjourney, Flux, DALL-E 3, Imagen).",
                "High-resolution user uploads are downscaled to 32x32 before inference, discarding fine artifacts.",
            ],
        }

    def predict(self, pil_img: Image.Image) -> dict[str, Any]:
        if not self.loaded or self.model is None:
            return {
                "detector_name": "ai_generated_detector",
                "model_version": self.version,
                "status": "unavailable",
                "predicted_label": None,
                "score": None,
                "raw_score": None,
                "temperature_T": None,
                "calibrated": False,
                "probabilities": None,
                "heatmap_path": None,
                "heatmap_type": "none",
                "explanation": self.load_error or "CIFAKE AI-generated detector checkpoint is unavailable.",
                "limitations": [
                    "Model checkpoint missing; no score was fabricated and CASIA was NOT used as a substitute.",
                ],
                "inference_ms": 0.0,
            }

        t0 = time.perf_counter()
        rgb = pil_img.convert("RGB")
        orig_w, orig_h = rgb.size
        downscaled = max(orig_w, orig_h) > 64

        inp = self.transform(rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(inp)[0]
            raw_probs = torch.softmax(logits, dim=0).cpu().numpy()
            cal_probs = torch.softmax(logits / max(0.1, self.temperature), dim=0).cpu().numpy()

        p_real_raw, p_ai_raw = float(raw_probs[0]), float(raw_probs[1])
        p_real, p_ai = float(cal_probs[0]), float(cal_probs[1])
        pred_label = self.class_names[1] if p_ai >= 0.5 else self.class_names[0]
        cal_active = abs(self.temperature - 1.0) > 1e-3
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        res_note = (
            f" Warning: Input ({orig_w}×{orig_h} px) was downscaled to 32×32 px for this CIFAKE model, "
            "which discards high-resolution synthesis cues."
            if downscaled
            else ""
        )

        lims = [
            "Trained exclusively on 32×32 CIFAKE images (CIFAR-10 real vs Stable Diffusion v1.4 fake).",
            "Does NOT establish accuracy on modern high-resolution AI generators (Midjourney, Flux, DALL-E 3, Imagen).",
            "An AI-generated classification is distinct from post-hoc image manipulation (CASIA task).",
        ]
        if downscaled:
            lims.insert(0, f"Domain/resolution mismatch: uploaded image ({orig_w}×{orig_h}) is much larger than native 32×32 training input.")

        return {
            "detector_name": "ai_generated_detector",
            "model_version": self.version,
            "status": "completed",
            "predicted_label": pred_label,
            "score": round(p_ai, 4),
            "prob": round(p_ai, 4),
            "raw_score": round(p_ai_raw, 4),
            "temperature_T": round(self.temperature, 4),
            "calibrated": cal_active,
            "domain_status": "out_of_domain_downscaled" if downscaled else "in_domain",
            "downscaled_from": [orig_w, orig_h] if downscaled else None,
            "input_resolution": f"{self.img_size}x{self.img_size}",
            "probabilities": {
                "real": round(p_real, 4),
                "ai_generated": round(p_ai, 4),
                "raw_real": round(p_real_raw, 4),
                "raw_ai_generated": round(p_ai_raw, 4),
            },
            "heatmap_path": None,
            "heatmap_type": "none",
            "explanation": (
                f"CifakeResNet32 (32×32) predicted '{pred_label}' "
                f"(val-calibrated AI-gen score: {p_ai:.3f}, raw softmax: {p_ai_raw:.3f}, T={self.temperature:.3f}).{res_note}"
                if cal_active
                else f"CifakeResNet32 (32×32) predicted '{pred_label}' "
                     f"(raw AI-gen score: {p_ai_raw:.3f}, real: {p_real_raw:.3f}).{res_note}"
            ),
            "limitations": lims,
            "inference_ms": elapsed_ms,
        }
