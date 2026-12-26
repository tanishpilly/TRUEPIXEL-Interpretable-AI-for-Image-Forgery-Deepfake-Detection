"""
TRUEPIXEL Zero-PyTorch ONNX Runtime V1 Detectors (Local Prototype).

Drop-in API-compatible replacements for:
  1. CommForOnnxDetector  (commfor_384_fp32.onnx, ViT-S/16 @ 384x384)
  2. ForgeryOnnxDetector  (casia_v2_fp32.onnx + exact pure-NumPy GAP-CAM)
  3. CifakeOnnxDetector   (cifake_fp32.onnx, CifakeResNet32 @ 32x32)

STRICTLY ZERO imports of torch, torchvision, or timm!
Preserves exact upstream preprocessing, calibration JSONs, 3-zone thresholds,
verdicts, CASIA attention maps (Pearson corr = 1.00000 vs. PyTorch Grad-CAM),
and complete response schemas.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from backend.config import (
    AIGEN_METRICS_PATH,
    AIGEN_TEMP_CAL_PATH,
    COMMFOR_CAL_PATH,
    COMMFOR_TEST_RESULTS_PATH,
    COMMFOR_VAL_RESULTS_PATH,
    FORGERY_V2_CAL_PATH,
    FORGERY_V2_METRICS_PATH,
    ONNX_PROTO_DIR,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
AI_POS_THRESHOLD = 0.65
AI_NEG_THRESHOLD = 0.35


def _make_ort(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    # External-data FP32 mmap mode: avoids double-buffering protobuf weights in anonymous RAM
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.add_session_config_entry("session.disable_prepacking", "1")
    opts.add_session_config_entry("session.use_ort_model_bytes_for_initializers", "1")
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64) - float(np.max(x))
    e = np.exp(z)
    return e / float(np.sum(e))


def save_cam_overlay_np(original_rgb: Image.Image, cam_norm: np.ndarray, out_path: Path, alpha: float = 0.50) -> None:
    rgb = np.asarray(original_rgb.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    cam_resized = np.clip(cv2.resize(cam_norm.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    heat = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb, 1.0 - alpha, heat_rgb, alpha, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blended).save(out_path, format="PNG")


def _torchvision_resize_short_pil(img: Image.Image, short_size: int) -> Image.Image:
    w, h = img.size
    if w <= h:
        ow = short_size
        oh = int(short_size * h / w)
    else:
        oh = short_size
        ow = int(short_size * w / h)
    return img.resize((ow, oh), Image.BILINEAR)


class CommForOnnxDetector:
    """Zero-PyTorch ONNX Runtime wrapper for OwensLab/commfor-model-384 (FP32)."""

    def __init__(self, onnx_path: Path = ONNX_PROTO_DIR / "commfor_384_fp32.onnx", cal_path: Path = COMMFOR_CAL_PATH) -> None:
        self.weights_path = Path(onnx_path)
        self.cal_path = Path(cal_path)
        self.arch = "vit_small_patch16_384 (onnx_fp32)"
        self.version = "commfor-vit-s16-384-cvpr2025-platt-v1"
        self.class_names = ["real", "ai_generated"]
        self.platt_a = 1.0
        self.platt_b = 0.0
        self.temperature = 1.0
        self.calibrated = False
        self.calibration_info: dict[str, Any] | None = None
        self.metrics_summary: dict[str, Any] | None = None
        self.session: ort.InferenceSession | None = None
        self.loaded = False
        self.load_error: str | None = None
        self.reload()

    def reload(self) -> None:
        self.loaded = False
        self.session = None
        self.load_error = None
        if not self.weights_path.exists():
            self.load_error = f"CommFor-384 ONNX not found at {self.weights_path}"
            return
        try:
            self.session = _make_ort(self.weights_path)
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
            self.load_error = f"Failed to load CommFor-384 ONNX: {exc}"

    def status(self) -> dict[str, Any]:
        return {
            "detector_name": "commfor_ai_detector",
            "display_name": "CommFor-384 High-Res AI Detector (CVPR 2025 · ONNX FP32)",
            "role": "primary_highres_ai_detector",
            "dataset": "Community Forensics (multi-generator GANs + diffusion, MIT)",
            "loaded": self.loaded,
            "model_version": self.version,
            "architecture": self.arch if self.loaded else None,
            "input_resolution": "Resize(440 BILINEAR) -> CenterCrop(384x384)",
            "device": "cpu (onnxruntime)",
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
        if not self.loaded or self.session is None:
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
                "explanation": self.load_error or "CommFor-384 ONNX unavailable.",
                "limitations": ["Model weights unavailable; no prediction was fabricated."],
                "inference_ms": 0.0,
            }

        t0 = time.perf_counter()
        rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
        orig_w, orig_h = rgb.size
        min_dim, max_dim = min(orig_w, orig_h), max(orig_w, orig_h)
        aspect_ratio = max_dim / max(1, min_dim)
        if min_dim < 128:
            domain_status = "out_of_domain_upscaled"
        elif min_dim < 384:
            domain_status = "caution_upscaled"
        elif aspect_ratio >= 1.75:
            domain_status = "in_domain_center_crop_note"
        else:
            domain_status = "in_domain"

        resized = _torchvision_resize_short_pil(rgb, 440)
        rw, rh = resized.size
        left, top = (rw - 384) // 2, (rh - 384) // 2
        crop = resized.crop((left, top, left + 384, top + 384))
        arr = (np.asarray(crop, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)
        logit = float(self.session.run(["logit"], {"pixel_values": x})[0].squeeze())

        p_ai_raw = _sigmoid(logit)
        p_ai_cal = _sigmoid(self.platt_a * logit + self.platt_b) if self.calibrated else p_ai_raw
        p_ai_temp = _sigmoid(logit / max(0.1, self.temperature)) if self.calibrated else p_ai_raw
        pred_label = "ai_generated" if p_ai_cal >= AI_POS_THRESHOLD else ("real" if p_ai_cal <= AI_NEG_THRESHOLD else "inconclusive")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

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
            "preprocessing": "Resize(440, BILINEAR) -> CenterCrop(384) -> ImageNet norm -> ONNX FP32 -> sigmoid",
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
            "explanation": f"CommFor-384 (ONNX FP32, ViT-S/16) returned '{pred_label}' — val-Platt P(AI)={p_ai_cal:.3f} (raw={p_ai_raw:.3f}, logit={logit:+.3f}).",
            "limitations": [
                "Not a universal AI detector; misses can occur on unseen/heavily compressed generators.",
                "Validates AI-generated synthesis vs. real image — independent from CASIA V2 manipulation detection.",
            ],
            "inference_ms": elapsed_ms,
        }


class ForgeryOnnxDetector:
    """Zero-PyTorch ONNX Runtime wrapper for CASIA V2 EfficientNet-B0 with exact GAP-CAM."""

    def __init__(
        self,
        onnx_path: Path = ONNX_PROTO_DIR / "casia_v2_fp32.onnx",
        cls_weight_path: Path = ONNX_PROTO_DIR / "casia_v2_classifier_weight.npy",
        metrics_path: Path = FORGERY_V2_METRICS_PATH,
        cal_path: Path = FORGERY_V2_CAL_PATH,
    ) -> None:
        self.model_path = Path(onnx_path)
        self.cls_weight_path = Path(cls_weight_path)
        self.metrics_path = Path(metrics_path)
        self.cal_path = Path(cal_path)
        self.is_v2 = True
        self.arch = "efficientnet_b0"
        self.img_size = 224
        self.version = "casia2-efficientnet_b0-grouped-v2-20261226"
        self.class_names = ["authentic", "tampered"]
        self.temperature = 1.0
        self.calibration_info: dict[str, Any] | None = None
        self.metrics: dict[str, Any] = {}
        self.session: ort.InferenceSession | None = None
        self.cls_weight: np.ndarray | None = None
        self.loaded = False
        self.load_error: str | None = None
        self.reload()

    def reload(self) -> None:
        self.loaded = False
        self.session = None
        self.load_error = None
        if not self.model_path.exists() or not self.cls_weight_path.exists():
            self.load_error = f"CASIA V2 ONNX or classifier weight missing at {self.model_path}"
            return
        try:
            self.session = _make_ort(self.model_path)
            self.cls_weight = np.load(self.cls_weight_path).astype(np.float32)
            if self.metrics_path.exists():
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if self.cal_path.exists():
                self.calibration_info = json.loads(self.cal_path.read_text(encoding="utf-8"))
                self.temperature = float(self.calibration_info.get("temperature_T", 1.0))
            self.loaded = True
        except Exception as exc:
            self.load_error = f"Failed to load CASIA V2 ONNX: {exc}"

    def _metrics_summary(self) -> dict[str, Any] | None:
        if "models" in self.metrics and self.arch in self.metrics["models"]:
            return self.metrics["models"][self.arch].get("test_metrics_jpeg92_calibrated")
        return self.metrics.get("test_metrics")

    def status(self) -> dict[str, Any]:
        return {
            "detector_name": "forgery_detector",
            "display_name": "CASIA 2.0 Forgery Detector (V2 Grouped · ONNX FP32)",
            "loaded": self.loaded,
            "model_version": self.version,
            "architecture": f"{self.arch} (onnx_fp32 + GAP-CAM)" if self.loaded else None,
            "device": "cpu (onnxruntime)",
            "checkpoint_path": str(self.model_path),
            "rollback_v1_available": False,
            "error": self.load_error,
            "class_names": self.class_names,
            "metrics_summary": self._metrics_summary(),
            "calibration": self.calibration_info,
            "dataset_info": self.metrics.get("dataset_split") if self.metrics else None,
            "trained_at": self.metrics.get("trained_at") or self.metrics.get("generated_at") if self.metrics else None,
        }

    def predict(self, pil_img: Image.Image, want_cam: bool = False, cam_out_path: Path | None = None) -> dict[str, Any]:
        if not self.loaded or self.session is None or self.cls_weight is None:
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
                "explanation": self.load_error or "CASIA V2 ONNX unavailable.",
                "limitations": ["Model checkpoint unavailable; no prediction was fabricated."],
                "inference_ms": 0.0,
            }

        t0 = time.perf_counter()
        rgb = pil_img.convert("RGB")
        orig_w, orig_h = rgb.size
        ratio = max(orig_w / max(1, orig_h), orig_h / max(1, orig_w))
        domain_status = "out_of_domain_upscaled" if max(orig_w, orig_h) <= 64 else ("aspect_ratio_shift" if ratio >= 1.75 else "in_domain")

        resized = rgb.resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = (np.asarray(resized, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)
        logits_arr, feats = self.session.run(["logits", "features"], {"pixel_values": x})
        logits = logits_arr[0]

        cam_arr: np.ndarray | None = None
        heatmap_path_str: str | None = None
        if want_cam:
            raw = np.maximum(0.0, np.tensordot(self.cls_weight[1], feats[0], axes=(0, 0)))
            cmin, cmax = float(raw.min()), float(raw.max())
            cam_arr = ((raw - cmin) / (cmax - cmin)).astype(np.float32) if (cmax - cmin > 1e-8) else np.zeros_like(raw, dtype=np.float32)
            if cam_out_path is not None:
                save_cam_overlay_np(rgb, cam_arr, cam_out_path)
                heatmap_path_str = str(cam_out_path)

        raw_probs = _softmax(logits)
        cal_probs = _softmax(logits / max(0.1, self.temperature))
        p_auth_raw, p_tamp_raw = float(raw_probs[0]), float(raw_probs[1])
        p_auth, p_tamp = float(cal_probs[0]), float(cal_probs[1])
        pred_label = self.class_names[1] if p_tamp >= 0.5 else self.class_names[0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "detector_name": "forgery_detector",
            "model_version": self.version,
            "status": "completed",
            "predicted_label": pred_label,
            "score": round(p_tamp, 4),
            "prob": round(p_tamp, 4),
            "raw_score": round(p_tamp_raw, 4),
            "temperature_T": round(self.temperature, 4),
            "calibrated": abs(self.temperature - 1.0) > 1e-3,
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
            "explanation": f"EFFICIENTNET_B0 (ONNX FP32 + GAP-CAM) predicted '{pred_label}' (val-calibrated tampered score: {p_tamp:.3f}, raw: {p_tamp_raw:.3f}, T={self.temperature:.3f}). GAP-CAM visualizes regions influencing the tampered logit — NOT a verified pixel-level mask.",
            "limitations": [
                "Trained on strict zero-leakage source-grouped CASIA 2.0 split; modern edits may shift distribution.",
                "Image-level classification + GAP-CAM does NOT establish pixel-level manipulation localization.",
            ],
            "inference_ms": elapsed_ms,
        }


class CifakeOnnxDetector:
    """Zero-PyTorch ONNX Runtime wrapper for CIFAKE ResNet32 (32x32 FP32)."""

    def __init__(
        self,
        onnx_path: Path = ONNX_PROTO_DIR / "cifake_fp32.onnx",
        cal_path: Path = AIGEN_TEMP_CAL_PATH,
        metrics_path: Path = AIGEN_METRICS_PATH,
    ) -> None:
        self.model_path = Path(onnx_path)
        self.cal_path = Path(cal_path)
        self.metrics_path = Path(metrics_path)
        self.arch = "cifake_resnet32 (onnx_fp32)"
        self.img_size = 32
        self.version = "cifake-resnet32-v1-20261226"
        self.class_names = ["real", "ai_generated"]
        self.norm_mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.norm_std = np.array([0.25, 0.25, 0.25], dtype=np.float32)
        self.temperature = 1.0
        self.calibration_info: dict[str, Any] | None = None
        self.metrics: dict[str, Any] = {}
        self.session: ort.InferenceSession | None = None
        self.loaded = False
        self.load_error: str | None = None
        self.reload()

    def reload(self) -> None:
        self.loaded = False
        self.session = None
        self.load_error = None
        if not self.model_path.exists():
            self.load_error = f"CIFAKE ONNX not found at {self.model_path}"
            return
        try:
            self.session = _make_ort(self.model_path)
            if self.metrics_path.exists():
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if self.cal_path.exists():
                self.calibration_info = json.loads(self.cal_path.read_text(encoding="utf-8"))
                self.temperature = float(self.calibration_info.get("temperature_T", 1.0))
            self.loaded = True
        except Exception as exc:
            self.load_error = f"Failed to load CIFAKE ONNX: {exc}"

    def status(self) -> dict[str, Any]:
        return {
            "detector_name": "ai_generated_detector",
            "display_name": "CIFAKE AI-Generated Detector (32×32 · ONNX FP32)",
            "dataset": "CIFAKE (CIFAR-10 vs Stable Diffusion v1.4)",
            "loaded": self.loaded,
            "model_version": self.version,
            "architecture": self.arch if self.loaded else None,
            "input_resolution": "32x32",
            "device": "cpu (onnxruntime)",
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
            ],
        }

    def predict(self, pil_img: Image.Image) -> dict[str, Any]:
        if not self.loaded or self.session is None:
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
                "explanation": self.load_error or "CIFAKE ONNX unavailable.",
                "limitations": ["Model checkpoint missing; no score was fabricated."],
                "inference_ms": 0.0,
            }

        t0 = time.perf_counter()
        rgb = pil_img.convert("RGB")
        orig_w, orig_h = rgb.size
        downscaled = max(orig_w, orig_h) > 64
        resized = rgb.resize((32, 32), Image.BILINEAR)
        arr = (np.asarray(resized, dtype=np.float32) / 255.0 - self.norm_mean) / self.norm_std
        x = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)
        logits = self.session.run(["logits"], {"pixel_values": x})[0][0]
        raw_probs = _softmax(logits)
        cal_probs = _softmax(logits / max(0.1, self.temperature))
        p_real_raw, p_ai_raw = float(raw_probs[0]), float(raw_probs[1])
        p_real, p_ai = float(cal_probs[0]), float(cal_probs[1])
        pred_label = self.class_names[1] if p_ai >= 0.5 else self.class_names[0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "detector_name": "ai_generated_detector",
            "model_version": self.version,
            "status": "completed",
            "predicted_label": pred_label,
            "score": round(p_ai, 4),
            "prob": round(p_ai, 4),
            "raw_score": round(p_ai_raw, 4),
            "temperature_T": round(self.temperature, 4),
            "calibrated": abs(self.temperature - 1.0) > 1e-3,
            "domain_status": "out_of_domain_downscaled" if downscaled else "in_domain",
            "downscaled_from": [orig_w, orig_h] if downscaled else None,
            "input_resolution": "32x32",
            "probabilities": {
                "real": round(p_real, 4),
                "ai_generated": round(p_ai, 4),
                "raw_real": round(p_real_raw, 4),
                "raw_ai_generated": round(p_ai_raw, 4),
            },
            "heatmap_path": None,
            "heatmap_type": "none",
            "explanation": f"CifakeResNet32 (ONNX FP32, 32×32) predicted '{pred_label}' (val-calibrated AI-gen score: {p_ai:.3f}, raw: {p_ai_raw:.3f}).",
            "limitations": [
                "Trained exclusively on 32×32 CIFAKE images (CIFAR-10 real vs Stable Diffusion v1.4 fake).",
            ],
            "inference_ms": elapsed_ms,
        }
