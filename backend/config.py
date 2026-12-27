"""TRUEPIXEL central configuration."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATASETS_DIR = PROJECT_ROOT / "datasets"
CASIA_DIR = DATASETS_DIR / "CASIA2"
GENIMAGE_DIR = DATASETS_DIR / "GenImage"
TRAINED_MODELS_DIR = PROJECT_ROOT / "trained_models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RUNTIME_DIR = Path(os.getenv("TRUEPIXEL_RUNTIME_DIR", str(PROJECT_ROOT / "runtime"))).resolve()
UPLOADS_DIR = RUNTIME_DIR / "uploads"
GENERATED_REPORTS_DIR = RUNTIME_DIR / "reports"
TEMP_DIR = RUNTIME_DIR / "temp"
SAMPLES_DIR = Path(os.getenv("TRUEPIXEL_SAMPLES_DIR", str(PROJECT_ROOT / "runtime" / "samples"))).resolve()
DB_PATH = Path(os.getenv("TRUEPIXEL_DB_PATH", str(RUNTIME_DIR / "truepixel.db"))).resolve()

_raw_cors = os.getenv("CORS_ORIGINS", "*").strip()
CORS_ORIGINS = [o.strip() for o in _raw_cors.split(",") if o.strip()] if _raw_cors else ["*"]

for _d in (TRAINED_MODELS_DIR, REPORTS_DIR, RUNTIME_DIR, UPLOADS_DIR, GENERATED_REPORTS_DIR, TEMP_DIR, SAMPLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "TIFF", "BMP", "WEBP"}

CASIA_ARCHIVE_DEFAULT = Path(os.getenv("CASIA_ARCHIVE_DEFAULT", str(DATASETS_DIR / "archive (5).zip")))
GENIMAGE_SEGMENT_DEFAULT = Path(os.getenv("GENIMAGE_SEGMENT_DEFAULT", str(DATASETS_DIR / "imagenet_glide-009.z01")))

FORGERY_MODEL_PATH = TRAINED_MODELS_DIR / "casia_forgery_best.pt"  # V1 rollback preserved untouched
FORGERY_METRICS_PATH = TRAINED_MODELS_DIR / "casia_forgery_metrics.json"
FORGERY_V2_MODEL_PATH = TRAINED_MODELS_DIR / "casia_forgery_grouped_v2.pt"
FORGERY_V2_CAL_PATH = TRAINED_MODELS_DIR / "casia_v2_temperature_calibration.json"
FORGERY_V2_METRICS_PATH = REPORTS_DIR / "casia_v2_metrics.json"
USE_FORGERY_V2 = True

AIGEN_MODEL_PATH = TRAINED_MODELS_DIR / "cifake_aigen_best.pt"
AIGEN_TEMP_CAL_PATH = TRAINED_MODELS_DIR / "cifake_temperature_calibration.json"
AIGEN_METRICS_PATH = REPORTS_DIR / "cifake_metrics.json"
CIFAKE_INSPECTION_PATH = REPORTS_DIR / "cifake_inspection.json"
CIFAKE_DIR = DATASETS_DIR / "CIFAKE"
AIGEN_HF_LOCAL_DIR = TRAINED_MODELS_DIR / "hf_ai_detector"

# Primary high-resolution AI-generated image detector (read-only from preserved candidate folder)
COMMFOR_MODEL_DIR = PROJECT_ROOT / "candidate_models" / "commfor-model-384"
COMMFOR_WEIGHTS_PATH = COMMFOR_MODEL_DIR / "model.safetensors"
COMMFOR_CAL_PATH = COMMFOR_MODEL_DIR / "commfor_val_calibration.json"
COMMFOR_TEST_RESULTS_PATH = PROJECT_ROOT / "commfor_positive_class_results.json"
COMMFOR_VAL_RESULTS_PATH = PROJECT_ROOT / "commfor_val_jpeg_results.json"

LOCALIZATION_METRICS_PATH = TRAINED_MODELS_DIR / "casia_localization_metrics.json"
DATASET_REPORT_PATH = REPORTS_DIR / "dataset_inspection_report.json"

# --- TRUEPIXEL V2 Multimodal & Pretrained Model Config ---
MULTIMODAL_DIR = RUNTIME_DIR / "multimodal"
VIDEO_DIR = MULTIMODAL_DIR / "video"
AUDIO_DIR = MULTIMODAL_DIR / "audio"
ATTRIBUTION_DIR = MULTIMODAL_DIR / "attribution"
for _d in (MULTIMODAL_DIR, VIDEO_DIR, AUDIO_DIR, ATTRIBUTION_DIR):
    _d.mkdir(parents=True, exist_ok=True)

V2_MAX_VIDEO_BYTES = int(os.getenv("TRUEPIXEL_MAX_VIDEO_MB", "150")) * 1024 * 1024  # 150 MiB streamed to ephemeral /tmp
V2_MAX_AUDIO_BYTES = 30 * 1024 * 1024   # 30 MB
V2_MIN_PERSISTENT_FREE_MB = int(os.getenv("TRUEPIXEL_MIN_FREE_MB", "24"))
V2_MIN_TEMP_FREE_MB = int(os.getenv("TRUEPIXEL_MIN_TEMP_FREE_MB", "32"))
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}

# Verified Apache-2.0 Hugging Face pretrained models (lazy-loaded to protect 1 GB production containers)
GEN_ATTRIBUTION_REPO = os.getenv("TRUEPIXEL_GEN_ATTR_REPO", "NYUAD-ComNets/NYUAD_AI-generated_images_detector")
VIDEO_DEEPFAKE_REPO = os.getenv("TRUEPIXEL_VIDEO_DF_REPO", "dima806/deepfake_vs_real_image_detection")
VIDEO_SPATIOTEMPORAL_REPO = os.getenv("TRUEPIXEL_VIDEO_MAE_REPO", "Vansh180/VideoMae-ffc23-deepfake-detector")
ENABLE_VIDEO_SPATIOTEMPORAL = os.getenv("TRUEPIXEL_ENABLE_VIDEOMAE", "1").strip().lower() not in ("0", "false", "no")
AUDIO_DEEPFAKE_REPO = os.getenv("TRUEPIXEL_AUDIO_DF_REPO", "MelodyMachine/Deepfake-audio-detection-V2")
AASIST_ONNX_PATH = TRAINED_MODELS_DIR / "aasist" / "aasist.onnx"
ENABLE_AASIST_ONNX = os.getenv("TRUEPIXEL_ENABLE_AASIST_ONNX", "1").strip().lower() not in ("0", "false", "no")
YUNET_MODEL_PATH = TRAINED_MODELS_DIR / "yunet" / "face_detection_yunet_2023mar.onnx"
# Zero-PyTorch ONNX prototype toggles (default OFF to keep current production behavior untouched)
USE_ONNX_V1 = os.getenv("TRUEPIXEL_USE_ONNX_V1", "0").strip().lower() in ("1", "true", "yes")
ENABLE_ONNX_SUBPROCESS_V2 = os.getenv("TRUEPIXEL_ENABLE_ONNX_SUBPROCESS_V2", "0").strip().lower() in ("1", "true", "yes")
ONNX_PROTO_DIR = Path(os.getenv("TRUEPIXEL_ONNX_DIR", str(PROJECT_ROOT / "runtime" / "onnx_proto"))).resolve()
# Allow lazy HF download/loading in local/GPU envs; set "0" on constrained 1 GB containers if desired
ENABLE_V2_LAZY_MODELS = os.getenv("TRUEPIXEL_ENABLE_V2_MODELS", "1").strip().lower() not in ("0", "false", "no")
# Max simultaneously cached lazy V2 models in RAM (1 keeps 4 GB cloud containers super safe; 0 = unlimited)
MAX_ACTIVE_V2_MODELS = int(os.getenv("TRUEPIXEL_MAX_ACTIVE_V2_MODELS", "1"))
# Optional RSS ceiling (MB) before refusing lazy V2 model loads (0 = no soft cap)
MAX_RSS_MB = int(os.getenv("TRUEPIXEL_MAX_RSS_MB", "0"))
# Optional container memory limit display hint (MB)
CONTAINER_MEMORY_LIMIT_MB = int(os.getenv("TRUEPIXEL_CONTAINER_MEMORY_MB", "0"))
# Explicit media retention policy (days before cleanup script removes uploaded V2 media)
MEDIA_RETENTION_DAYS = int(os.getenv("TRUEPIXEL_MEDIA_RETENTION_DAYS", "7"))

APP_VERSION = "2.0.0"
