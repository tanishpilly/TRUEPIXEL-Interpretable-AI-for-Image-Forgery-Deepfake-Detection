FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    TORCH_NUM_THREADS=1 \
    PORT=8000

WORKDIR /app

# Minimal system libraries for Pillow / OpenCV headless / ReportLab
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (keeps image much smaller than CUDA wheels)
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements-prod.txt .
RUN pip install -r requirements-prod.txt

# Copy backend source, active models, calibration files, reports, and static demo samples
COPY backend ./backend
COPY reports ./reports
COPY runtime/samples ./runtime/samples
COPY trained_models/casia_forgery_grouped_v2.pt ./trained_models/casia_forgery_grouped_v2.pt
COPY trained_models/casia_forgery_metrics.json ./trained_models/casia_forgery_metrics.json
COPY trained_models/casia_localization_metrics.json ./trained_models/casia_localization_metrics.json
COPY trained_models/casia_v2_temperature_calibration.json ./trained_models/casia_v2_temperature_calibration.json
COPY trained_models/cifake_aigen_best.pt ./trained_models/cifake_aigen_best.pt
COPY trained_models/cifake_temperature_calibration.json ./trained_models/cifake_temperature_calibration.json
COPY trained_models/temperature_calibration.json ./trained_models/temperature_calibration.json
COPY trained_models/yunet ./trained_models/yunet
COPY trained_models/aasist ./trained_models/aasist
COPY candidate_models/commfor-model-384 ./candidate_models/commfor-model-384
COPY commfor_positive_class_results.json ./commfor_positive_class_results.json
COPY commfor_val_jpeg_results.json ./commfor_val_jpeg_results.json

RUN mkdir -p /app/runtime/uploads /app/runtime/reports /app/runtime/temp

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -fsS http://127.0.0.1:${PORT}/api/health || exit 1

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
