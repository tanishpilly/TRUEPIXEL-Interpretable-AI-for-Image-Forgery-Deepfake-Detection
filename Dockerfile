# TRUEPIXEL Zero-PyTorch ONNX Production Dockerfile
# Rollback target: commit c004be1 (Railway deployment 15f62fdd-24ff-4beb-ac02-d856cfbca67e)
#
# Required Railway build arg / env:
#   TRUEPIXEL_ARTIFACT_BASE_URL=https://github.com/tanishpilly/TRUEPIXEL-Interpretable-AI-for-Image-Forgery-Deepfake-Detection/releases/download/truepixel-onnx-fp32-mmap-v1
#
# Build fails immediately if ANY artifact is missing, truncated, or fails SHA-256.
FROM python:3.11-slim

ARG TRUEPIXEL_ARTIFACT_BASE_URL

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    OPENCV_OPENCL_RUNTIME=disabled \
    TRUEPIXEL_USE_ONNX_V1=1 \
    TRUEPIXEL_ENABLE_ONNX_SUBPROCESS_V2=1 \
    TRUEPIXEL_ENABLE_V2_MODELS=0 \
    TRUEPIXEL_ENABLE_VIDEOMAE=0 \
    TRUEPIXEL_CONTAINER_MEMORY_MB=953 \
    TRUEPIXEL_ONNX_DIR=/app/models/onnx \
    PORT=8000

WORKDIR /app

# Minimal system libraries for Pillow / OpenCV headless / libsndfile / ReportLab
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*

# Strictly zero-PyTorch Python environment
COPY requirements-onnx-prod.txt .
RUN pip install --upgrade pip && pip install -r requirements-onnx-prod.txt

# Copy backend source, verification script, pinned manifest, calibration JSONs & metadata ONLY
# (NO .pt / .safetensors PyTorch weights, NO datasets, NO frontend, NO local uploads/DB)
COPY backend ./backend
COPY scripts/fetch_onnx_artifacts.py ./scripts/fetch_onnx_artifacts.py
COPY reports/dataset_inspection_report.json ./reports/dataset_inspection_report.json
COPY reports/cifake_inspection.json ./reports/cifake_inspection.json
COPY reports/cifake_metrics.json ./reports/cifake_metrics.json
COPY reports/casia_v2_metrics.json ./reports/casia_v2_metrics.json
COPY runtime/samples ./runtime/samples
COPY trained_models/casia_forgery_metrics.json ./trained_models/casia_forgery_metrics.json
COPY trained_models/casia_localization_metrics.json ./trained_models/casia_localization_metrics.json
COPY trained_models/casia_v2_temperature_calibration.json ./trained_models/casia_v2_temperature_calibration.json
COPY trained_models/cifake_temperature_calibration.json ./trained_models/cifake_temperature_calibration.json
COPY trained_models/temperature_calibration.json ./trained_models/temperature_calibration.json
COPY trained_models/yunet ./trained_models/yunet
COPY trained_models/aasist ./trained_models/aasist
COPY candidate_models/commfor-model-384/commfor_val_calibration.json ./candidate_models/commfor-model-384/commfor_val_calibration.json
COPY commfor_positive_class_results.json ./commfor_positive_class_results.json
COPY commfor_val_jpeg_results.json ./commfor_val_jpeg_results.json

# Download and SHA-256 verify all 10 pinned FP32 ONNX artifacts + 2 bundled helpers
# (9 unchanged v1 assets from truepixel-onnx-fp32-mmap-v1 + resnet50_t2v_fp32.onnx from pinned_url)
# Fails build cleanly if TRUEPIXEL_ARTIFACT_BASE_URL is missing/unreachable or ANY hash mismatches
RUN test -n "${TRUEPIXEL_ARTIFACT_BASE_URL}" && \
    python scripts/fetch_onnx_artifacts.py \
      --base-url "${TRUEPIXEL_ARTIFACT_BASE_URL}" \
      --onnx-dir /app/models/onnx \
      --report-out /app/reports/onnx_artifact_verification.json

# Guarantee zero prohibited ML frameworks entered the image
RUN python -c "import importlib.util, sys; bad=[m for m in ('torch','torchvision','timm','transformers','safetensors','sklearn') if importlib.util.find_spec(m) is not None]; print('Prohibited packages found:', bad); sys.exit(1 if bad else 0)"

RUN mkdir -p /app/runtime/uploads /app/runtime/reports /app/runtime/temp

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
  CMD curl -fsS http://127.0.0.1:${PORT}/api/health || exit 1

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
