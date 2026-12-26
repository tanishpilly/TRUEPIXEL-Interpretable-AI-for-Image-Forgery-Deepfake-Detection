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

APP_VERSION = "1.0.0"
