"""
Independent ForgeryDetector Service (CASIA 2.0 — Authentic vs Tampered).

Loads trained PyTorch ResNet18 or EfficientNet-B0 checkpoint from
trained_models/casia_forgery_best.pt. Generates Grad-CAM attention maps
(explicitly labeled as 'model_attention_map', NOT pixel-level localization proof).
Handles missing weights gracefully without fabricating predictions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from backend.config import (
    FORGERY_METRICS_PATH,
    FORGERY_MODEL_PATH,
    FORGERY_V2_CAL_PATH,
    FORGERY_V2_METRICS_PATH,
    FORGERY_V2_MODEL_PATH,
    TRAINED_MODELS_DIR,
    USE_FORGERY_V2,
)
from backend.forensic.gradcam import GradCAM, save_gradcam_overlay

TEMP_CAL_PATH = TRAINED_MODELS_DIR / "temperature_calibration.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_backbone(arch: str = "resnet18", num_classes: int = 2, pretrained: bool = False) -> tuple[nn.Module, nn.Module]:
    """Return (model, gradcam_target_layer)."""
    arch_low = arch.lower()
    if arch_low == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_f, num_classes))
        target_layer = model.layer4[-1]
        return model, target_layer
    elif arch_low == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_f, num_classes))
        target_layer = model.features[-1]
        return model, target_layer
    else:
        raise ValueError(f"Unsupported architecture '{arch}'. Use 'resnet18' or 'efficientnet_b0'.")


class ForgeryDetector:
    """Thread-safe inference wrapper for CASIA 2.0 binary manipulation detector."""

    def __init__(
        self,
        model_path: Path | None = None,
        metrics_path: Path | None = None,
        cal_path: Path | None = None,
    ) -> None:
        use_v2 = model_path is None and USE_FORGERY_V2 and FORGERY_V2_MODEL_PATH.exists()
        self.model_path = model_path if model_path is not None else (FORGERY_V2_MODEL_PATH if use_v2 else FORGERY_MODEL_PATH)
        self.metrics_path = metrics_path if metrics_path is not None else (FORGERY_V2_METRICS_PATH if use_v2 else FORGERY_METRICS_PATH)
        self.cal_path = cal_path if cal_path is not None else (FORGERY_V2_CAL_PATH if use_v2 else TEMP_CAL_PATH)
        self.is_v2 = use_v2 or ("v2" in self.model_path.name.lower())
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: nn.Module | None = None
        self.target_layer: nn.Module | None = None
        self.arch: str = "resnet18"
        self.version: str = "unavailable"
        self.img_size: int = 224
        self.class_names: list[str] = ["authentic", "tampered"]
        self.metrics: dict[str, Any] = {}
        self.temperature: float = 1.0
        self.calibration_info: dict[str, Any] | None = None
        self.loaded: bool = False
        self.load_error: str | None = None
        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self.reload()

    def reload(self) -> None:
        self.loaded = False
        self.model = None
        self.load_error = None
        if not self.model_path.exists():
            self.version = "untrained_missing_weights"
            self.load_error = f"Checkpoint not found at {self.model_path}. Run scripts/train_casia_forgery.py first."
            return
        try:
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
            self.arch = ckpt.get("arch", "resnet18")
            self.img_size = int(ckpt.get("img_size", 224))
            self.class_names = ckpt.get("class_names", ["authentic", "tampered"])
            self.version = ckpt.get("model_version", f"casia2-{self.arch}-v1")
            self.transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            model, target_layer = build_backbone(self.arch, num_classes=len(self.class_names), pretrained=False)
            model.load_state_dict(ckpt["state_dict"])
            model.to(self.device)
            model.eval()
            self.model = model
            self.target_layer = target_layer
            if self.metrics_path.exists():
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if self.cal_path.exists():
                self.calibration_info = json.loads(self.cal_path.read_text(encoding="utf-8"))
                self.temperature = float(self.calibration_info.get("temperature_T", 1.0))
            else:
                self.calibration_info = None
                self.temperature = 1.0
            self.loaded = True
        except Exception as exc:
            self.load_error = f"Failed to load forgery checkpoint: {exc}"
            self.version = "load_error"

    def _metrics_summary(self) -> dict[str, Any] | None:
        if not self.metrics:
            return None
        if "models" in self.metrics and self.arch in self.metrics["models"]:
            return self.metrics["models"][self.arch].get("test_metrics_jpeg92_calibrated")
        return self.metrics.get("test_metrics")

    def status(self) -> dict[str, Any]:
        return {
            "detector_name": "forgery_detector",
            "display_name": "CASIA 2.0 Forgery Detector (V2 Grouped)" if self.is_v2 else "CASIA 2.0 Forgery Detector (V1)",
            "loaded": self.loaded,
            "model_version": self.version,
            "architecture": self.arch if self.loaded else None,
            "device": str(self.device),
            "checkpoint_path": str(self.model_path),
            "rollback_v1_available": FORGERY_MODEL_PATH.exists(),
            "error": self.load_error,
            "class_names": self.class_names,
            "metrics_summary": self._metrics_summary(),
            "calibration": self.calibration_info,
            "dataset_info": self.metrics.get("dataset_split") if self.metrics else {
                "train_used": self.metrics.get("train_used"),
                "val_count": self.metrics.get("val_count"),
                "test_count": self.metrics.get("test_count"),
                "split_strategy": "strict_transitive_source_grouped",
            } if self.metrics else None,
            "trained_at": self.metrics.get("trained_at") or self.metrics.get("generated_at") if self.metrics else None,
        }

    def predict(
        self,
        pil_img: Image.Image,
        want_cam: bool = False,
        cam_out_path: Path | None = None,
    ) -> dict[str, Any]:
        if not self.loaded or self.model is None or self.target_layer is None:
            return {
                "detector_name": "forgery_detector",
                "model_version": self.version,
                "status": "unavailable",
                "predicted_label": None,
                "score": None,
                "probabilities": None,
                "heatmap_path": None,
                "heatmap_type": "none",
                "cam": None,
                "explanation": self.load_error or "Forgery model weights are not loaded.",
                "limitations": ["Model checkpoint unavailable; no prediction was fabricated."],
                "inference_ms": 0.0,
            }

        t0 = time.perf_counter()
        rgb = pil_img.convert("RGB")
        orig_w, orig_h = rgb.size
        ratio = max(orig_w / max(1, orig_h), orig_h / max(1, orig_w))
        if max(orig_w, orig_h) <= 64:
            domain_status = "out_of_domain_upscaled"
        elif ratio >= 1.75:
            domain_status = "aspect_ratio_shift"
        else:
            domain_status = "in_domain"
        inp = self.transform(rgb).unsqueeze(0).to(self.device)
        cam_arr: np.ndarray | None = None
        heatmap_path_str: str | None = None

        if want_cam:
            gradcam = GradCAM(self.model, self.target_layer)
            try:
                cam_arr, _cls_idx, logits = gradcam.generate(inp, target_class=1)  # Always inspect tampered-class attention
            finally:
                gradcam.remove_hooks()
            if cam_out_path is not None:
                save_gradcam_overlay(rgb, cam_arr, cam_out_path)
                heatmap_path_str = str(cam_out_path)
        else:
            with torch.no_grad():
                logits = self.model(inp)

        raw_probs = torch.softmax(logits[0], dim=0).cpu().numpy()
        cal_probs = torch.softmax(logits[0] / max(0.1, self.temperature), dim=0).cpu().numpy()
        del inp, logits
        p_auth_raw, p_tamp_raw = float(raw_probs[0]), float(raw_probs[1])
        p_auth, p_tamp = float(cal_probs[0]), float(cal_probs[1])
        pred_label = self.class_names[1] if p_tamp >= 0.5 else self.class_names[0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cal_active = abs(self.temperature - 1.0) > 1e-3

        return {
            "detector_name": "forgery_detector",
            "model_version": self.version,
            "status": "completed",
            "predicted_label": pred_label,
            "score": round(p_tamp, 4),
            "prob": round(p_tamp, 4),
            "raw_score": round(p_tamp_raw, 4),
            "temperature_T": round(self.temperature, 4),
            "calibrated": cal_active,
            "domain_status": domain_status,
            "input_size_orig": [orig_w, orig_h],
            "label": pred_label,
            "probabilities": {
                "authentic": round(p_auth, 4),
                "tampered": round(p_tamp, 4),
                "raw_authentic": round(p_auth_raw, 4),
                "raw_tampered": round(p_tamp_raw, 4),
            },
            "heatmap_path": heatmap_path_str,
            "heatmap_type": "model_attention_map" if heatmap_path_str else "none",
            "cam": cam_arr,
            "explanation": (
                f"{self.arch.upper()} trained on CASIA 2.0 predicted '{pred_label}' "
                f"(val-calibrated tampered score: {p_tamp:.3f}, raw uncalibrated softmax: {p_tamp_raw:.3f}, T={self.temperature:.3f}). "
                "Grad-CAM visualizes regions influencing the classifier's tampered logit — NOT a verified pixel-level forgery mask."
                if cal_active
                else f"{self.arch.upper()} trained on CASIA 2.0 predicted '{pred_label}' "
                     f"(raw tampered softmax: {p_tamp_raw:.3f}, authentic: {p_auth_raw:.3f}). "
                     "Grad-CAM visualizes regions influencing the classifier's tampered logit — NOT a verified pixel-level forgery mask."
            ),
            "limitations": [
                "Trained on strict zero-leakage source-grouped CASIA 2.0 split (4,800 balanced train / 1,863 val / 1,863 test); modern edits or social-media images may shift distribution.",
                "Temperature scaling (fitted strictly on grouped validation logits) improves ECE, but score is still NOT absolute certainty.",
                "Image-level classification + Grad-CAM does NOT establish pixel-level manipulation localization.",
            ] if self.is_v2 else [
                "Trained on 1,800 CASIA 2.0 images (splicing/copy-move, mostly 384×256); modern edits or social-media images may shift distribution.",
                "Audit revealed source-photo overlap across splits (75/270 test images); treat metrics as preliminary until group-split retraining.",
                "Temperature scaling (fitted strictly on validation logits) improves ECE from 0.197 to 0.084, but score is still NOT certainty.",
                "Image-level classification + Grad-CAM (IoU=0.085) does NOT establish pixel-level manipulation localization.",
            ],
            "inference_ms": elapsed_ms,
        }
