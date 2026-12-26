"""
TRUEPIXEL V2 — Video Deepfake & Manipulation Forensics Service.

Architecture:
  - Video decoding & metadata extraction: OpenCV (`cv2.VideoCapture`) +
    optional `ffprobe`/`imageio-ffmpeg` fallback for codecs/durations.
  - Face region extraction: built-in OpenCV Haar Cascade frontal face detector
    (zero extra download). Optional YOLO integration is listed honestly in the
    Model Registry as optional/uninstalled.
  - Frame-level deepfake detector: Apache-2.0 pretrained ViT classifier
    `dima806/deepfake_vs_real_image_detection` (lazy-loaded singleton).
  - Temporal consistency analysis: inter-frame grayscale luminance delta,
    color histogram correlation, and per-frame prediction variance / flicker.

SCIENTIFIC HONESTY:
  - Frame-level classification + temporal heuristics is NOT an end-to-end 3D
    spatio-temporal video transformer (e.g., VideoMAE).
  - A single high-scoring frame NEVER triggers a video-level deepfake verdict;
    aggregation uses median, trimmed mean, consistency ratio, and frame count.
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from backend.config import (
    ALLOWED_VIDEO_EXTENSIONS,
    ENABLE_ONNX_SUBPROCESS_V2,
    ENABLE_V2_LAZY_MODELS,
    ENABLE_VIDEO_SPATIOTEMPORAL,
    MAX_RSS_MB,
    ONNX_PROTO_DIR,
    RUNTIME_DIR,
    VIDEO_DEEPFAKE_REPO,
    VIDEO_SPATIOTEMPORAL_REPO,
    YUNET_MODEL_PATH,
)
from backend.models.onnx_subprocess_runner import run_onnx_isolated
from backend.runtime_metrics import get_runtime_memory_mb, memory_pressure_exceeded


def _to_rel(path: Path) -> str | None:
    try:
        return path.resolve().relative_to(RUNTIME_DIR.resolve()).as_posix()
    except ValueError:
        return None


class VideoForensicsService:
    """Lazy-loaded video deepfake and temporal-consistency analysis pipeline."""

    def __init__(self, repo_id: str = VIDEO_DEEPFAKE_REPO, commfor_detector: Any = None) -> None:
        self.repo_id = repo_id
        self.version = f"vit-deepfake-frame-v1 ({repo_id})"
        self.device: Any = "cpu"
        self.onnx_fp32_path = ONNX_PROTO_DIR / "dima806_fp32.onnx"
        self.onnx_subprocess_enabled = bool(ENABLE_ONNX_SUBPROCESS_V2 and self.onnx_fp32_path.exists())
        # Zero-extra-RAM general-scene synthetic detector (reuses already-loaded CommFor-384 singleton!)
        self.commfor_detector = commfor_detector
        # Optional BSD-3-Clause ResNet50 T2V specialist (93.97 MB FP32 ONNX, isolated subprocess)
        self.t2v_onnx_path = ONNX_PROTO_DIR / "resnet50_t2v_fp32.onnx"
        self.t2v_subprocess_enabled = bool(ENABLE_ONNX_SUBPROCESS_V2 and self.t2v_onnx_path.exists())
        self.t2v_repo = "gaetanbrison/deepfake-detector-resnet50-t2v-sora-veo2"
        self.processor = None
        self.model = None
        self.fake_idx = 1
        self.loaded = False
        self.load_error: str | None = None
        self.last_status = "unloaded_lazy"

        # Spatiotemporal 3D VideoMAE (MIT, 16 frames x 224x224, lazy-loaded)
        self.videomae_repo = VIDEO_SPATIOTEMPORAL_REPO
        self.videomae_version = f"videomae-base-ffc23-v1 ({VIDEO_SPATIOTEMPORAL_REPO})"
        self.videomae_processor = None
        self.videomae_model = None
        self.videomae_fake_idx = 1
        self.videomae_loaded = False
        self.videomae_error: str | None = None
        self.videomae_status = "disabled_resource_limit" if not (ENABLE_V2_LAZY_MODELS and ENABLE_VIDEO_SPATIOTEMPORAL) else "unloaded_lazy"

        # OpenCV 5.x compatible YuNet ONNX face detector (MIT, 227 KB)
        self.yunet = None
        self.yunet_path = YUNET_MODEL_PATH
        self.face_detector_kind = "unavailable"
        if hasattr(cv2, "FaceDetectorYN_create") and YUNET_MODEL_PATH.exists():
            try:
                self.yunet = cv2.FaceDetectorYN_create(str(YUNET_MODEL_PATH), "", (320, 320), 0.70, 0.30, 5000)
                self.face_detector_kind = "yunet_onnx"
            except Exception:
                self.yunet = None

        # Legacy OpenCV 4.x Haar fallback (not present in OpenCV 5.1+)
        self.face_cascade = None
        if self.yunet is None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if Path(cascade_path).exists():
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
                self.face_detector_kind = "haar_cascade"

    def unload(self) -> bool:
        """Release cached frame-ViT and VideoMAE weights from RAM."""
        was_loaded = self.loaded or self.model is not None or self.videomae_loaded or self.videomae_model is not None
        self.model = None
        self.processor = None
        self.loaded = False
        self.last_status = "disabled_resource_limit" if not ENABLE_V2_LAZY_MODELS else "unloaded_lazy"
        self.videomae_model = None
        self.videomae_processor = None
        self.videomae_loaded = False
        self.videomae_status = "disabled_resource_limit" if not (ENABLE_V2_LAZY_MODELS and ENABLE_VIDEO_SPATIOTEMPORAL) else "unloaded_lazy"
        gc.collect()
        return was_loaded

    def ensure_videomae_loaded(self) -> bool:
        """Strict-load MIT 3D spatiotemporal VideoMAE checkpoint with HF 4->5 bias key remap."""
        if self.videomae_loaded and self.videomae_model is not None and self.videomae_processor is not None:
            return True
        if not ENABLE_V2_LAZY_MODELS or not ENABLE_VIDEO_SPATIOTEMPORAL:
            self.videomae_error = (
                "VideoMAE 3D spatiotemporal model is disabled via TRUEPIXEL_ENABLE_V2_MODELS=0 "
                "or TRUEPIXEL_ENABLE_VIDEOMAE=0."
            )
            self.videomae_status = "disabled_resource_limit"
            return False
        over, rss = memory_pressure_exceeded(MAX_RSS_MB, head_room_mb=500)
        if over:
            self.videomae_error = (
                f"Skipped loading VideoMAE to avoid OOM: RSS {rss} MiB exceeds safe headroom "
                f"under TRUEPIXEL_MAX_RSS_MB={MAX_RSS_MB}."
            )
            self.videomae_status = "disabled_resource_limit"
            return False
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            from transformers import VideoMAEConfig, VideoMAEForVideoClassification, VideoMAEImageProcessor

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.videomae_status = "loading"
            cfg = VideoMAEConfig.from_pretrained(self.videomae_repo)
            weights_path = hf_hub_download(self.videomae_repo, "model.safetensors")
            raw_sd = load_file(weights_path)
            remapped = {}
            for k, v in raw_sd.items():
                if k.endswith(".attention.attention.q_bias"):
                    remapped[k.replace(".q_bias", ".query.bias")] = v
                    remapped[k.replace(".q_bias", ".key.bias")] = torch.zeros_like(v)
                elif k.endswith(".attention.attention.v_bias"):
                    remapped[k.replace(".v_bias", ".value.bias")] = v
                else:
                    remapped[k] = v
            model = VideoMAEForVideoClassification(cfg)
            model.load_state_dict(remapped, strict=True)
            del raw_sd, remapped
            model.to(self.device)
            model.eval()
            self.videomae_processor = VideoMAEImageProcessor.from_pretrained(self.videomae_repo)
            self.videomae_model = model
            id2label = {int(k): str(v).lower() for k, v in (cfg.id2label or {}).items()}
            self.videomae_fake_idx = next((k for k, v in id2label.items() if "fake" in v or "deep" in v), 1)
            self.videomae_loaded = True
            self.videomae_error = None
            self.videomae_status = "inference_ready"
            return True
        except Exception as exc:
            self.videomae_loaded = False
            self.videomae_model = None
            self.videomae_processor = None
            self.videomae_error = f"Failed to load VideoMAE '{self.videomae_repo}': {exc}"
            self.videomae_status = "failed_to_load"
            return False

    def ensure_loaded(self) -> bool:
        if self.loaded and self.model is not None and self.processor is not None:
            return True
        if ENABLE_ONNX_SUBPROCESS_V2 and not self.onnx_fp32_path.exists():
            self.load_error = (
                f"FP32 ONNX video deepfake artifact missing at '{self.onnx_fp32_path}'. "
                "Verify TRUEPIXEL_ONNX_DIR contains dima806_fp32.onnx and dima806_fp32.data."
            )
            self.last_status = "error"
            return False
        if not ENABLE_V2_LAZY_MODELS:
            self.load_error = (
                "Pretrained video deepfake model is currently unavailable in this runtime "
                "(memory-gated via TRUEPIXEL_ENABLE_V2_MODELS=0 and FP32 ONNX subprocess disabled)."
            )
            self.last_status = "disabled_resource_limit"
            return False
        over, rss = memory_pressure_exceeded(MAX_RSS_MB, head_room_mb=450)
        if over:
            self.load_error = (
                f"Skipped loading '{self.repo_id}' to avoid OOM: current RSS {rss} MiB "
                f"exceeds safe headroom under TRUEPIXEL_MAX_RSS_MB={MAX_RSS_MB}."
            )
            self.last_status = "disabled_resource_limit"
            return False
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.last_status = "loading"
            # dima806 stores weights inside checkpoint-3571 (safetensors) or root
            loaded_sub = None
            for sub in (None, "checkpoint-3571", "checkpoint-28265"):
                try:
                    kwargs = {"subfolder": sub} if sub else {}
                    self.processor = AutoImageProcessor.from_pretrained(self.repo_id, **kwargs)
                    model = AutoModelForImageClassification.from_pretrained(self.repo_id, **kwargs)
                    loaded_sub = sub
                    break
                except Exception:
                    continue
            else:
                raise RuntimeError(f"Could not locate loadable weights in '{self.repo_id}'.")

            model.to(self.device)
            model.eval()
            self.model = model
            id2label = {int(k): str(v).lower() for k, v in (model.config.id2label or {}).items()}
            self.fake_idx = next((k for k, v in id2label.items() if "fake" in v or "deep" in v), 1)
            self.version = f"vit-deepfake-frame-v1 ({self.repo_id}{'/' + loaded_sub if loaded_sub else ''})"
            self.loaded = True
            self.load_error = None
            self.last_status = "ready"
            return True
        except Exception as exc:
            self.loaded = False
            self.model = None
            self.processor = None
            self.load_error = f"Failed to load video deepfake model '{self.repo_id}': {exc}"
            self.last_status = "error"
            return False

    def metadata_dict(self) -> dict[str, Any]:
        inf_status = (
            "inference_ready"
            if (self.loaded or self.onnx_subprocess_enabled)
            else (
                "failed_to_load"
                if self.last_status == "error"
                else ("disabled_resource_limit" if not ENABLE_V2_LAZY_MODELS else self.last_status)
            )
        )
        return {
            "id": "video_deepfake_detector",
            "model_name": "ViT Frame-Level Deepfake Detector + Temporal Analyzer",
            "task": "video_deepfake_detection",
            "modality": "video",
            "role": "video_frame_classifier_onnx_subprocess" if self.onnx_subprocess_enabled else "video_frame_classifier_lazy",
            "architecture": "ViTForImageClassification (FP32 ONNX isolated subprocess) + YuNet/Haar Face Crop + Temporal Heuristics (NOT 3D VideoMAE)" if self.onnx_subprocess_enabled else "ViTForImageClassification + OpenCV Haar Face Crop + Temporal Heuristics (NOT 3D VideoMAE)",
            "version": self.version,
            "weight_source": f"https://huggingface.co/{self.repo_id}",
            "license": "Apache-2.0",
            "supported_formats": sorted(e.lstrip(".").upper() for e in ALLOWED_VIDEO_EXTENSIONS),
            "preprocessing": "Uniform frame sampling (up to 6 frames in isolated FP32 ONNX subprocess), optional face crop (+25% margin), ViT 224x224 RGB" if self.onnx_subprocess_enabled else "Uniform frame sampling (up to 16 frames), optional face crop (+25% margin), ViT 224x224 RGB",
            "hardware_requirements": "CPU (isolated FP32 ONNX subprocesses: dima806 ~411 MB peak, optional ResNet50-T2V ~161 MB peak; CommFor-384 +0 MB extra RAM)" if self.onnx_subprocess_enabled else "CPU (>=4 GB cloud RAM recommended) or CUDA GPU; weights 327.3 MB",
            "memory_requirements": {"weights_mb": 421.4 if self.t2v_subprocess_enabled else 327.4, "estimated_runtime_delta_mb": 411, "recommended_container_mb": 1024} if self.onnx_subprocess_enabled else {"weights_mb": 327.3, "estimated_runtime_delta_mb": 560, "recommended_container_mb": 4096},
            "branch_availability": {
                "dima806_face": bool(self.onnx_subprocess_enabled or self.loaded),
                "commfor_general": bool(self.commfor_detector is not None and getattr(self.commfor_detector, "loaded", False)),
                "resnet50_t2v": bool(self.t2v_subprocess_enabled),
            },
            "model_status": "available_onnx_subprocess" if self.onnx_subprocess_enabled else ("missing_artifact" if ENABLE_ONNX_SUBPROCESS_V2 else ("available_lazy" if ENABLE_V2_LAZY_MODELS else "disabled_resource_limit")),
            "runtime_status": inf_status,
            "process_rss_mb": get_runtime_memory_mb(),
            "loaded": self.loaded,
            "inference_ready": bool((self.loaded and self.model is not None) or self.onnx_subprocess_enabled),
            "inference_status": inf_status,
            "spatiotemporal_architecture": False,
            "error": self.load_error,
            "limitations": [
                "Multi-branch 2D frame-level ensemble (dima806 face-deepfake + CommFor-384 general-scene + optional ResNet50-T2V) — NOT an end-to-end 3D spatio-temporal video transformer (e.g., VideoMAE / TimeSformer).",
                "Observed FakeParts real-video false-positive rate was 12.5% (2/16 YouTube-derived clips); do NOT treat 92.3% unseen-T2V benchmark accuracy as universal accuracy.",
                "Temporal consistency metrics (histogram correlation, luminance delta, flicker) are heuristic indicators.",
                "Non-face AI videos fall back to CommFor-384 and optional ResNet50-T2V; heavily filtered, CGI, or compressed real videos may trigger false positives.",
                "Single high-scoring frames never trigger a video-level deepfake verdict; aggregation requires sustained multi-frame evidence across >= 50% of sampled frames.",
            ],
        }

    def _predict_frame_rgb(self, rgb_img: Image.Image) -> tuple[float, str]:
        import torch

        inputs = self.processor(images=rgb_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=0).cpu().tolist()
        del inputs, logits
        fake_p = float(probs[self.fake_idx]) if self.fake_idx < len(probs) else 0.0
        lbl = "fake" if fake_p >= 0.5 else "real"
        return fake_p, lbl

    def videomae_metadata_dict(self) -> dict[str, Any]:
        return {
            "id": "videomae_spatiotemporal_detector",
            "model_name": "VideoMAE-Base 3D Spatiotemporal Deepfake Detector (FF++)",
            "task": "video_spatiotemporal_deepfake_detection",
            "modality": "video",
            "role": "video_3d_transformer_lazy",
            "architecture": "VideoMAEForVideoClassification (16 frames x 224x224, tubelet 3D attention)",
            "version": self.videomae_version,
            "weight_source": f"https://huggingface.co/{self.videomae_repo}",
            "license": "MIT (base: MCG-NJU/videomae-base-finetuned-kinetics; data: FaceForensics++ research terms)",
            "supported_formats": sorted(e.lstrip(".").upper() for e in ALLOWED_VIDEO_EXTENSIONS),
            "preprocessing": "16 uniformly sampled RGB frames -> VideoMAEImageProcessor 224x224 ImageNet norm (strict q/v bias remap for HF 5.x)",
            "hardware_requirements": "CPU (>=4 GB cloud RAM recommended) or CUDA GPU; weights 344.9 MB",
            "memory_requirements": {"weights_mb": 344.9, "estimated_runtime_delta_mb": 580, "recommended_container_mb": 4096},
            "model_status": "available_lazy" if (ENABLE_V2_LAZY_MODELS and ENABLE_VIDEO_SPATIOTEMPORAL) else "disabled_resource_limit",
            "runtime_status": self.videomae_status,
            "process_rss_mb": get_runtime_memory_mb(),
            "loaded": self.videomae_loaded,
            "inference_ready": bool(self.videomae_loaded and self.videomae_model is not None),
            "inference_status": self.videomae_status,
            "spatiotemporal_architecture": True,
            "error": self.videomae_error,
            "limitations": [
                "Fine-tuned primarily on FaceForensics++ facial manipulation clips — may generalize unevenly to non-face AI-generated videos (e.g., Sora/Runway landscapes).",
                "Processes 16 uniformly sampled frames per clip; ultra-short glitches between sampled frames may be missed.",
                "Not combined blindly with frame-level ViT probabilities; both scores are reported separately.",
            ],
        }

    def _predict_videomae_clip(self, bgr_frames: list[np.ndarray]) -> dict[str, Any] | None:
        if not self.ensure_videomae_loaded():
            return None
        try:
            import torch

            # Uniformly sample or pad to exactly 16 frames
            n = len(bgr_frames)
            if n == 0:
                return None
            idxs = [int(round(i * (n - 1) / 15.0)) for i in range(16)] if n > 1 else [0] * 16
            rgb_clip = [cv2.cvtColor(bgr_frames[i], cv2.COLOR_BGR2RGB) for i in idxs]
            t0 = time.perf_counter()
            inputs = self.videomae_processor(rgb_clip, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.videomae_model(**inputs).logits[0]
                probs = torch.softmax(logits, dim=0).cpu().tolist()
            del inputs, logits
            fake_p = float(probs[self.videomae_fake_idx]) if self.videomae_fake_idx < len(probs) else 0.0
            return {
                "status": "completed",
                "model_version": self.videomae_version,
                "fake_probability": round(fake_p, 4),
                "real_probability": round(1.0 - fake_p, 4),
                "predicted_label": "fake" if fake_p >= 0.5 else "real",
                "frames_used": 16,
                "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)[:200]}

    def _extract_face_crop(self, bgr: np.ndarray) -> tuple[Image.Image | None, dict[str, int] | None]:
        H, W = bgr.shape[:2]
        if self.yunet is not None:
            try:
                self.yunet.setInputSize((W, H))
                _ok, faces = self.yunet.detect(bgr)
                if faces is not None and len(faces) > 0:
                    best = max(faces, key=lambda f: float(f[2]) * float(f[3]) * float(f[-1]))
                    x, y, w, h = int(best[0]), int(best[1]), int(best[2]), int(best[3])
                    if w >= 32 and h >= 32:
                        pad_x, pad_y = int(w * 0.25), int(h * 0.25)
                        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
                        x1, y1 = min(W, x + w + pad_x), min(H, y + h + pad_y)
                        crop_rgb = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                        return Image.fromarray(crop_rgb), {"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0), "detector": "yunet_onnx"}
            except Exception:
                pass
            return None, None
        if self.face_cascade is None:
            return None, None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))
        if len(faces) == 0:
            return None, None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        pad_x, pad_y = int(w * 0.25), int(h * 0.25)
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(W, x + w + pad_x), min(H, y + h + pad_y)
        crop_rgb = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        return Image.fromarray(crop_rgb), {"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0), "detector": "haar_cascade"}

    def analyze_video(
        self,
        video_path: Path,
        out_dir: Path,
        max_frames: int = 12,
    ) -> dict[str, Any]:
        """Extract metadata, sample representative frames, score with ViT + temporal analysis."""
        t0 = time.perf_counter()
        use_onnx_sub = bool(self.onnx_subprocess_enabled and self.onnx_fp32_path.exists())
        if use_onnx_sub:
            # Cap at 6 frames inside the isolated FP32 ONNX subprocess (benchmarked at ~603 MB combined peak)
            max_frames = min(max_frames, 6)
        out_dir.mkdir(parents=True, exist_ok=True)
        frames_dir = out_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to decode video file (corrupted or unsupported codec).")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            codec = "".join([chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]).strip("\x00 ") or "unknown"

            if width <= 0 or height <= 0:
                raise ValueError("Video stream contains no valid dimensions or frames.")

            # Sample frame indices cleanly across the duration
            if frame_count <= 0:
                # Fallback sequential scan limit
                indices = list(range(0, max_frames * 15, 15))
            elif frame_count <= max_frames:
                indices = list(range(frame_count))
            else:
                step = (frame_count - 1) / float(max_frames - 1)
                indices = sorted({int(round(i * step)) for i in range(max_frames)})

            sampled_frames: list[tuple[int, float, np.ndarray]] = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                ts = (idx / fps) if fps > 0 else 0.0
                sampled_frames.append((idx, ts, bgr))
        finally:
            cap.release()

        if not sampled_frames:
            raise ValueError("No readable video frames could be extracted from this file.")

        actual_duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else (sampled_frames[-1][1] if sampled_frames else 0.0)
        video_meta = {
            "width": width,
            "height": height,
            "fps": round(fps, 3) if fps > 0 else None,
            "frame_count": frame_count if frame_count > 0 else len(sampled_frames),
            "duration_seconds": round(actual_duration, 2),
            "codec": codec,
            "sampled_frames_count": len(sampled_frames),
        }

        # Temporal consistency heuristics across consecutive sampled frames
        lum_deltas: list[float] = []
        hist_corrs: list[float] = []
        prev_gray: np.ndarray | None = None
        prev_hist: np.ndarray | None = None

        model_ready = False if use_onnx_sub else self.ensure_loaded()
        commfor_ready = bool(self.commfor_detector is not None and getattr(self.commfor_detector, "loaded", False))
        t2v_ready = bool(ENABLE_ONNX_SUBPROCESS_V2 and self.t2v_onnx_path.exists())
        runtime_mode = "unavailable"
        subprocess_telemetry: dict[str, Any] | None = None
        t2v_telemetry: dict[str, Any] | None = None
        onnx_batch_tensors: list[np.ndarray] = []
        t2v_batch_tensors: list[np.ndarray] = []
        frame_results: list[dict[str, Any]] = []
        fake_scores: list[float] = []
        commfor_scores: list[float] = []
        t2v_scores: list[float] = []
        faces_detected_count = 0
        _im_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        _im_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        for pos, (f_idx, ts, bgr) in enumerate(sampled_frames):
            # Resize thumbnail for UI & fast temporal analysis
            small_h = min(360, height)
            small_w = max(16, int(width * (small_h / max(1, height))))
            thumb = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([thumb], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            cv2.normalize(hist, hist)

            lum_delta = None
            hist_corr = None
            if prev_gray is not None and prev_gray.shape == gray.shape:
                lum_delta = round(float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))) / 255.0, 4)
                lum_deltas.append(lum_delta)
            if prev_hist is not None:
                hist_corr = round(float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)), 4)
                hist_corrs.append(hist_corr)
            prev_gray = gray
            prev_hist = hist

            frame_file = frames_dir / f"frame_{pos:02d}.jpg"
            cv2.imwrite(str(frame_file), thumb, [cv2.IMWRITE_JPEG_QUALITY, 82])

            full_rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            face_img, face_box = self._extract_face_crop(bgr)
            has_face = face_img is not None
            if has_face:
                faces_detected_count += 1

            fake_prob = None
            frame_label = None
            analysis_target = "face_crop" if has_face else "full_frame"
            if use_onnx_sub:
                rgb_target = face_img if has_face else full_rgb_pil
                resized = rgb_target.convert("RGB").resize((224, 224), Image.BILINEAR)
                arr = ((np.asarray(resized, dtype=np.float32) / 255.0) - 0.5) / 0.5
                onnx_batch_tensors.append(arr.transpose(2, 0, 1).astype(np.float32))
            elif model_ready:
                rgb_target = face_img if has_face else full_rgb_pil
                fake_prob, frame_label = self._predict_frame_rgb(rgb_target)
                fake_scores.append(fake_prob)
                runtime_mode = "pytorch_in_process"

            # Branch 2: Zero-extra-RAM CommFor-384 full-frame general synthetic score
            cf_score = None
            if commfor_ready:
                try:
                    cf_res = self.commfor_detector.predict(full_rgb_pil)
                    if cf_res.get("status") == "completed" and isinstance(cf_res.get("score"), (int, float)):
                        cf_score = float(cf_res["score"])
                        commfor_scores.append(cf_score)
                except Exception:
                    cf_score = None

            # Branch 3: Optional ResNet50-T2V tensor preparation (224x224 ImageNet norm, full-frame)
            if t2v_ready:
                r_t2v = full_rgb_pil.resize((224, 224), Image.BILINEAR)
                a_t2v = ((np.asarray(r_t2v, dtype=np.float32) / 255.0) - _im_mean) / _im_std
                t2v_batch_tensors.append(a_t2v.transpose(2, 0, 1).astype(np.float32))

            frame_conf = None
            if fake_prob is not None:
                dist = abs(fake_prob - 0.5)
                frame_conf = "high" if dist >= 0.30 else ("moderate" if dist >= 0.15 else "low")

            frame_results.append({
                "frame_index": f_idx,
                "timestamp_sec": round(ts, 2),
                "thumbnail_rel_path": _to_rel(frame_file),
                "thumbnail_url": f"/media/{_to_rel(frame_file)}" if _to_rel(frame_file) else None,
                "face_detected": has_face,
                "face_box": face_box,
                "analysis_target": analysis_target,
                "deepfake_score": round(fake_prob, 4) if fake_prob is not None else None,
                "commfor_score": round(cf_score, 4) if cf_score is not None else None,
                "t2v_score": None,
                "confidence_label": frame_conf,
                "predicted_label": frame_label,
                "suspicious": bool(fake_prob is not None and fake_prob >= 0.65),
                "luminance_delta": lum_delta,
                "histogram_correlation": hist_corr,
            })

        if use_onnx_sub and onnx_batch_tensors:
            batch = np.stack(onnx_batch_tensors, axis=0).astype(np.float32)
            try:
                sub = run_onnx_isolated(self.onnx_fp32_path, batch, timeout_sec=120, max_mem_mb=700)
                logits_list = sub["outputs"]
                if len(logits_list) == len(frame_results):
                    for fr, raw_logits in zip(frame_results, logits_list):
                        lg = np.asarray(raw_logits, dtype=np.float64)
                        lg = lg - np.max(lg)
                        ex = np.exp(lg)
                        probs = ex / np.sum(ex)
                        fp = float(probs[self.fake_idx]) if self.fake_idx < len(probs) else 0.0
                        dist = abs(fp - 0.5)
                        fr["deepfake_score"] = round(fp, 4)
                        fr["confidence_label"] = "high" if dist >= 0.30 else ("moderate" if dist >= 0.15 else "low")
                        fr["predicted_label"] = "fake" if fp >= 0.5 else "real"
                        fr["suspicious"] = bool(fp >= 0.65)
                        fake_scores.append(fp)
                    model_ready = True
                    runtime_mode = "onnx_fp32_isolated_subprocess"
                    subprocess_telemetry = {
                        "child_rss_mb": sub.get("child_rss_mb"),
                        "child_peak_rss_mb": sub.get("child_peak_rss_mb"),
                        "worker_ms": sub.get("elapsed_ms"),
                        "torch_imported_child": sub.get("torch_imported"),
                        "frames_scored": len(onnx_batch_tensors),
                    }
                    self.load_error = None
                else:
                    self.load_error = f"Isolated ONNX worker returned {len(logits_list)} outputs for {len(frame_results)} frames."
            except Exception as exc:
                self.load_error = f"Isolated FP32 ONNX video worker failed: {exc}"
                model_ready = False
                runtime_mode = "unavailable"

        # Branch 3 execution: sequential isolated subprocess (never concurrent with dima806 -> minimal peak RAM!)
        if t2v_ready and t2v_batch_tensors:
            t2v_batch = np.stack(t2v_batch_tensors, axis=0).astype(np.float32)
            try:
                sub_t2v = run_onnx_isolated(self.t2v_onnx_path, t2v_batch, timeout_sec=90, max_mem_mb=550)
                t2v_logits = sub_t2v["outputs"]
                if len(t2v_logits) == len(frame_results):
                    for fr, raw_lg in zip(frame_results, t2v_logits):
                        lg = np.asarray(raw_lg, dtype=np.float64)
                        lg = lg - np.max(lg)
                        ex = np.exp(lg)
                        probs = ex / np.sum(ex)
                        tp = float(probs[1]) if len(probs) > 1 else 0.0
                        fr["t2v_score"] = round(tp, 4)
                        t2v_scores.append(tp)
                    t2v_telemetry = {
                        "child_rss_mb": sub_t2v.get("child_rss_mb"),
                        "child_peak_rss_mb": sub_t2v.get("child_peak_rss_mb"),
                        "worker_ms": sub_t2v.get("elapsed_ms"),
                        "torch_imported_child": sub_t2v.get("torch_imported"),
                        "frames_scored": len(t2v_batch_tensors),
                    }
            except Exception:
                t2v_scores = []

        # Aggregate temporal consistency metrics
        mean_lum_delta = round(float(np.mean(lum_deltas)), 4) if lum_deltas else None
        mean_hist_corr = round(float(np.mean(hist_corrs)), 4) if hist_corrs else None
        score_std = round(float(np.std(fake_scores)), 4) if len(fake_scores) >= 2 else None
        flicker_events = sum(1 for d in lum_deltas if d >= 0.22) + sum(1 for c in hist_corrs if c <= 0.45)

        temporal = {
            "mean_luminance_delta": mean_lum_delta,
            "mean_histogram_correlation": mean_hist_corr,
            "prediction_score_std": score_std,
            "abrupt_transition_events": flicker_events,
            "faces_detected_frames": faces_detected_count,
            "face_coverage_ratio": round(faces_detected_count / max(1, len(sampled_frames)), 3),
        }

        # Update per-frame suspicious flag if ANY active specialist strongly flags the frame
        for fr in frame_results:
            ds = fr.get("deepfake_score")
            cs = fr.get("commfor_score")
            ts_ = fr.get("t2v_score")
            fr["suspicious"] = bool(
                (ds is not None and ds >= 0.65)
                or (cs is not None and cs >= 0.80)
                or (ts_ is not None and ts_ >= 0.75)
            )

        suspicious_frames = [
            {
                "frame_index": f["frame_index"],
                "timestamp_sec": f["timestamp_sec"],
                "score": f["deepfake_score"],
                "commfor_score": f.get("commfor_score"),
                "t2v_score": f.get("t2v_score"),
                "confidence_label": f.get("confidence_label"),
                "target": f["analysis_target"],
            }
            for f in frame_results
            if f["suspicious"]
        ]
        suspicious_timeline = [
            {
                "timestamp_sec": f["timestamp_sec"],
                "frame_index": f["frame_index"],
                "event": "elevated_deepfake_score" if f["suspicious"] else ("abrupt_transition" if ((f["luminance_delta"] or 0) >= 0.22 or (f["histogram_correlation"] is not None and f["histogram_correlation"] <= 0.45)) else "normal"),
                "score": f["deepfake_score"],
                "commfor_score": f.get("commfor_score"),
                "t2v_score": f.get("t2v_score"),
                "target": f["analysis_target"],
                "luminance_delta": f["luminance_delta"],
                "histogram_correlation": f["histogram_correlation"],
            }
            for f in frame_results
            if f["suspicious"] or (f["luminance_delta"] or 0) >= 0.22 or (f["histogram_correlation"] is not None and f["histogram_correlation"] <= 0.45)
        ]

        def _trimmed_agg(vals: list[float]) -> float | None:
            if not vals:
                return None
            ss = sorted(vals)
            med = float(np.median(ss))
            tr = ss[1:-1] if len(ss) >= 5 else ss
            return round(0.55 * med + 0.45 * float(np.mean(tr)), 4)

        dima_agg = _trimmed_agg(fake_scores)
        cf_agg = _trimmed_agg(commfor_scores)
        t2v_agg = _trimmed_agg(t2v_scores)

        dima_flagged = sum(1 for s in fake_scores if s >= 0.65)
        cf_flagged = sum(1 for s in commfor_scores if s >= 0.65)
        t2v_flagged = sum(1 for s in t2v_scores if s >= 0.65)

        dima_trig = bool(dima_agg is not None and len(fake_scores) >= 3 and dima_agg >= 0.65 and (dima_flagged / len(fake_scores)) >= 0.50)
        cf_trig = bool(cf_agg is not None and len(commfor_scores) >= 3 and cf_agg >= 0.80 and (cf_flagged / len(commfor_scores)) >= 0.50)
        t2v_trig = bool(t2v_agg is not None and len(t2v_scores) >= 3 and t2v_agg >= 0.75 and (t2v_flagged / len(t2v_scores)) >= 0.50)

        branch_scores = {
            "dima806_face": {
                "label": "dima806 ViT (Face-Deepfake Specialist)",
                "license": "Apache-2.0",
                "status": "completed" if fake_scores else "unavailable",
                "agg_score": dima_agg,
                "threshold": 0.65,
                "flagged_frames": dima_flagged if fake_scores else None,
                "frames_scored": len(fake_scores),
                "triggered": dima_trig,
                "role": "Face-crop / frame deepfake classification (strong on LivePortrait/InsightFace)",
            },
            "commfor_general": {
                "label": "CommFor-384 ViT (General-Scene Synthetic)",
                "license": "MIT",
                "status": "completed" if commfor_scores else "unavailable",
                "agg_score": cf_agg,
                "threshold": 0.80,
                "flagged_frames": cf_flagged if commfor_scores else None,
                "frames_scored": len(commfor_scores),
                "triggered": cf_trig,
                "role": "Full-frame multi-generator synthetic check (+0 MB extra RAM; strong on CogVideoX/Mochi/OpenSora)",
            },
            "resnet50_t2v": {
                "label": "ResNet50-T2V (Sora/Veo2/T2V Specialist)",
                "license": "BSD-3-Clause",
                "status": "completed" if t2v_scores else ("optional_artifact_missing" if not t2v_ready else "error"),
                "agg_score": t2v_agg,
                "threshold": 0.75,
                "flagged_frames": t2v_flagged if t2v_scores else None,
                "frames_scored": len(t2v_scores),
                "triggered": t2v_trig,
                "role": "Full-frame text-to-video specialist (FakeParts: Sora/Veo2/Wan2.1/LTX/OpenSora)",
            },
        }
        triggered_branches = [k for k, v in branch_scores.items() if v["triggered"]]
        any_branch_ready = bool(fake_scores or commfor_scores or t2v_scores)

        # Conservative multi-branch domain status & verdict
        # (NEVER claim LIKELY REAL VIDEO from absence of detections!)
        face_cov = temporal["face_coverage_ratio"]
        if commfor_scores and t2v_scores:
            domain_status = "MULTI_BRANCH_GENERAL_AND_T2V"
            domain_note = (
                "Evaluated with 3 independent specialist branches: dima806 (face-deepfake), "
                "CommFor-384 (general-scene synthetic, +0 MB extra RAM), and ResNet50-T2V (Sora/Veo2/T2V). "
                "No 3D temporal transformer (VideoMAE) is active in this 1 GB runtime."
            )
        elif commfor_scores:
            domain_status = "MULTI_BRANCH_GENERAL_AND_FACE"
            domain_note = (
                "Evaluated with 2 independent branches: dima806 (face-deepfake) + CommFor-384 "
                "(general-scene synthetic, +0 MB extra RAM). Covers non-face scenes better than dima806 alone, "
                "though ResNet50-T2V and 3D VideoMAE are not active in this runtime."
            )
        elif faces_detected_count == 0:
            domain_status = "OUT_OF_DOMAIN_NO_FACES"
            domain_note = (
                "No faces were detected across sampled frames. dima806 is a 2D face/image deepfake "
                "classifier — non-face or generative AI videos (Gemini/Veo, Sora, Runway, Kling) fall outside its validated scope."
            )
        elif face_cov < 0.50:
            domain_status = "PARTIAL_DOMAIN_LOW_FACE_COVERAGE"
            domain_note = (
                f"Faces were detected in only {faces_detected_count}/{len(sampled_frames)} sampled frames ({face_cov*100:.0f}%). "
                "Remaining frames were scored full-frame outside the face-deepfake domain."
            )
        else:
            domain_status = "FRAME_LEVEL_FACE_ONLY"
            domain_note = (
                f"Faces detected in {faces_detected_count}/{len(sampled_frames)} sampled frames ({face_cov*100:.0f}%), "
                "but analysis uses 2D frame-level spatial classification ONLY (no 3D temporal / VideoMAE model)."
            )

        if not any_branch_ready:
            verdict = "INCONCLUSIVE"
            agg_score = None
            reasoning = self.load_error or "No video specialist models were available; extracted metadata and temporal signals only."
        else:
            max_frames_scored = max(len(fake_scores), len(commfor_scores), len(t2v_scores))
            if triggered_branches:
                agg_score = max(float(branch_scores[k]["agg_score"]) for k in triggered_branches)
                verdict = "SYNTHETIC INDICATORS DETECTED"
                trig_desc = ", ".join(
                    f"{branch_scores[k]['label']} ({branch_scores[k]['agg_score']*100:.1f}%, {branch_scores[k]['flagged_frames']}/{branch_scores[k]['frames_scored']} frames >= 65%)"
                    for k in triggered_branches
                )
                reasoning = (
                    f"Sustained multi-frame synthetic indicators detected by {len(triggered_branches)} specialist branch(es): "
                    f"{trig_desc}. Individual model scores are kept separate (uncalibrated); verify flagged timestamps manually. "
                    "Does not cryptographically identify the specific generator."
                )
            elif max_frames_scored < 3:
                agg_score = dima_agg if dima_agg is not None else (cf_agg if cf_agg is not None else t2v_agg)
                verdict = "INCONCLUSIVE"
                reasoning = (
                    f"Video contained only {max_frames_scored} readable frame(s) — insufficient evidence for any assessment."
                )
            else:
                # Choose primary display score conservatively (dima806 if available, else CommFor)
                agg_score = max(
                    [s for s in (dima_agg, cf_agg, t2v_agg) if s is not None],
                    default=None,
                )
                verdict = "INCONCLUSIVE"
                parts = []
                if dima_agg is not None:
                    parts.append(f"dima806={dima_agg*100:.1f}% ({dima_flagged}/{len(fake_scores)})")
                if cf_agg is not None:
                    parts.append(f"CommFor-384={cf_agg*100:.1f}% ({cf_flagged}/{len(commfor_scores)})")
                if t2v_agg is not None:
                    parts.append(f"ResNet50-T2V={t2v_agg*100:.1f}% ({t2v_flagged}/{len(t2v_scores)})")
                reasoning = (
                    f"No specialist branch reached sustained multi-frame threshold across {max_frames_scored} sampled frames "
                    f"({', '.join(parts)}). This does NOT establish that the video is authentic or non-AI-generated."
                )
            model_ready = True

        # Optional 3D spatiotemporal VideoMAE clip inference (separate from frame-level ViT score)
        spatiotemporal_result = None
        if len(sampled_frames) >= 4 and ENABLE_V2_LAZY_MODELS and ENABLE_VIDEO_SPATIOTEMPORAL:
            spatiotemporal_result = self._predict_videomae_clip([s[2] for s in sampled_frames])

        video_conf_tier = None
        if agg_score is not None:
            dist = abs(agg_score - 0.5)
            video_conf_tier = "high" if dist >= 0.30 else ("moderate" if dist >= 0.15 else "low")

        forensic_structure = {
            "overall_assessment": verdict,
            "authenticity_status": "NOT ESTABLISHED",
            "model_prediction": (
                "Multi-branch scores — " + " | ".join(
                    f"{k}: {v['agg_score']*100:.1f}% ({v['flagged_frames']}/{v['frames_scored']} >=65%{' · TRIGGERED' if v['triggered'] else ''})"
                    for k, v in branch_scores.items() if v["agg_score"] is not None
                )
                if any_branch_ready
                else "No frame-level model prediction available"
            ),
            "measured_score_label": "Highest triggered/observed uncalibrated specialist branch score (trimmed-median)" if agg_score is not None else "Score unavailable",
            "measured_score_value": agg_score,
            "domain_status": domain_status,
            "evidence_observed": [
                f"{len(sampled_frames)} uniformly sampled frames ({'capped at 6 in 1 GB ONNX mode' if use_onnx_sub else 'standard sampling'}).",
                *(
                    f"{v['label']}: {v['agg_score']*100:.1f}% (flagged {v['flagged_frames']}/{v['frames_scored']} >= 65%, thr={int(v['threshold']*100)}%, triggered={'YES' if v['triggered'] else 'no'})."
                    for v in branch_scores.values() if v["agg_score"] is not None
                ),
                f"Face coverage (YuNet): {faces_detected_count}/{len(sampled_frames)} frames ({face_cov*100:.0f}%).",
                f"Temporal consistency: mean luminance delta={mean_lum_delta}, mean histogram correlation={mean_hist_corr}, abrupt transitions={flicker_events}.",
            ],
            "scope_and_limitations": [
                domain_note,
                "Multi-branch frame-level ensemble: FakeParts benchmark (n=76 clips) measured 92.3% Acc / 94.4% Recall / 12.5% FPR on unseen T2V when all 3 branches run; 75.0% Acc / 69.4% Recall with dima806 + CommFor-384 only (vs 51.9% / 30.6% baseline).",
                "3D spatiotemporal VideoMAE is disabled in this 1 GB runtime.",
                "Cannot cryptographically identify specific generators (e.g., Gemini/Veo, Sora, Runway, Kling) or guarantee zero false positives on heavily filtered/CGI real clips.",
            ],
            "does_not_establish": [
                "Zero suspicious frames does NOT prove the video is authentic or non-AI-generated.",
                "FakeParts real clips are YouTube-derived (n=16); real-world smartphone/CGI footage FPR requires ongoing validation.",
                "Does NOT rule out edits between sampled frames or audio-visual lip-sync manipulation.",
            ],
        }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gc.collect()
        return {
            "status": "completed" if model_ready else "partial_model_unavailable",
            "runtime_mode": runtime_mode,
            "subprocess_telemetry": subprocess_telemetry,
            "t2v_subprocess_telemetry": t2v_telemetry,
            "branch_scores": branch_scores,
            "triggered_branches": triggered_branches,
            "model_name": "Multi-Branch Video Forensics (dima806 Face + CommFor-384 General + Optional ResNet50-T2V)",
            "model_version": self.version,
            "weight_source": f"https://huggingface.co/{self.repo_id}",
            "license": "Apache-2.0 (frame ViT) / MIT (VideoMAE & YuNet)",
            "face_detector": self.face_detector_kind,
            "spatiotemporal_architecture": bool(spatiotemporal_result and spatiotemporal_result.get("status") == "completed"),
            "spatiotemporal_videomae": spatiotemporal_result,
            "implemented_vs_planned": {
                "implemented": [
                    "Uniform frame sampling & OpenCV container metadata extraction",
                    f"Face cropping via {self.face_detector_kind} (+25% margin)",
                    "Frame-level spatial ViT deepfake classification (Apache-2.0)",
                    "3D spatiotemporal VideoMAE-Base classification (MIT, strict q/v bias remap; active when enabled)",
                    "Inter-frame luminance delta, histogram correlation & flicker heuristics",
                    "Conservative trimmed-median multi-frame aggregation & suspicious timeline",
                ],
                "planned_not_implemented": [
                    "Optical-flow / lip-sync audio-visual cross-modal coherence network",
                ],
            },
            "final_verdict": verdict,
            "authenticity_status": "NOT ESTABLISHED",
            "domain_status": domain_status,
            "domain_note": domain_note,
            "score_type": "uncalibrated_frame_level_synthetic_score" if agg_score is not None else "unavailable",
            "video_deepfake_score": agg_score,
            "video_confidence_tier": video_conf_tier,
            "reasoning": reasoning,
            "forensic_structure": forensic_structure,
            "video_metadata": video_meta,
            "temporal_consistency": temporal,
            "suspicious_frames": suspicious_frames,
            "suspicious_timeline": suspicious_timeline,
            "frames": frame_results,
            "limitations": self.metadata_dict()["limitations"],
            "inference_ms": elapsed_ms,
        }
