# TRUEPIXEL V2 — Railway 4 GB RAM Activation Runbook

Current Railway production plan limit (verified via RailQL `railway.memory.limit`):
- **`999,997,440` bytes (~953 MiB / 1 GB)** — upgrade required in Railway dashboard before enabling `TRUEPIXEL_ENABLE_V2_MODELS=1`.

## 1. Docker & Dependencies Already Prepared
- [requirements-prod.txt](requirements-prod.txt) now includes `c2pa-python>=0.6.0`, `transformers>=4.40.0`, `soundfile>=0.12.1`, and `imageio-ffmpeg>=0.5.1`.
  - All V2 Hugging Face dependencies are **lazily imported** inside `ensure_loaded()` so baseline RSS remains ~615 MB while `TRUEPIXEL_ENABLE_V2_MODELS=0`.
- [Dockerfile](Dockerfile) now copies `trained_models/yunet/face_detection_yunet_2023mar.onnx` (227 KB, MIT) for OpenCV 5.1+ `cv2.FaceDetectorYN` face detection.

## 2. Measured Memory Budget (Actual Local + Railway Linux Telemetry)

| Component | Weight Size | Measured / Est. RSS Delta | License |
|---|---|---|---|
| V1 Eager Core (`CommFor-384` + `CASIA V2` + `CIFAKE` + `c2pa-python` + `YuNet`) | ~106 MB | **611.6 MB** baseline RSS (live Railway Linux) | MIT / Research / Apache-2.0 |
| `NYUAD-ComNets/NYUAD_AI-generated_images_detector` | 327.3 MB | ~+520 MB (lazy) | Apache-2.0 |
| `dima806/deepfake_vs_real_image_detection` | 327.3 MB | ~+560 MB (lazy) | Apache-2.0 |
| `Vansh180/VideoMae-ffc23-deepfake-detector` (3D spatiotemporal, strict remap) | 344.9 MB | **+375 MB** peak measured (847→919 MB; drops to 543 MB on unload) | MIT |
| `MelodyMachine/Deepfake-audio-detection-V2` | 360.8 MB | ~+620 MB (lazy) | Apache-2.0 |

- **With `TRUEPIXEL_MAX_ACTIVE_V2_MODELS=1` (default):** backend auto-evicts inactive lazy V2 models between modalities, keeping peak RSS around **~1.3–1.9 GB** inside a **4 GB** Railway container!

## 3. Steps After Upgrading Railway to Hobby Plan (up to 8 GB RAM per replica)
1. In **Railway → Workspace (`tanishpilly's Projects`) → Settings → Plans / Billing**, upgrade from **Trial** (1 GB RAM cap per replica) to **Hobby** (\$5/month, includes \$5 usage credit; automatically scales up to **8 GB RAM / 8 vCPU per replica**, billed per second at \$10/GB-month RAM).
   - *Note:* Railway does **not** have a manual "4 GB RAM" slider inside service Settings — vertical RAM scaling is automatic up to the plan's per-replica limit. Keep `numReplicas: 1` (already configured).
   - *Do not change billing programmatically.*
2. In **Railway → `truepixel-backend` → Variables**, set:
   - `TRUEPIXEL_ENABLE_V2_MODELS=1`
   - `TRUEPIXEL_MAX_ACTIVE_V2_MODELS=1`
   - `TRUEPIXEL_ENABLE_VIDEOMAE=1`
   - `TRUEPIXEL_CONTAINER_MEMORY_MB=4096`
   - `TRUEPIXEL_MAX_RSS_MB=3600` (soft OOM headroom guard)
3. Redeploy `truepixel-backend`.
4. Verify live endpoints:
   - `GET /api/health` → `v2_lazy_models_enabled: true`, `face_detector: "yunet_onnx"`
   - `GET /api/models/registry` → 13 entries, `disabled_resource_limit: 0`
   - `POST /api/analyze/generator-attribution`, `/api/analyze/video`, `/api/analyze/audio` → real inference scores + PDF downloads.
5. Schedule or call `POST /api/system/cleanup-media?retention_days=7` periodically so uploaded videos/audio do not fill the 500 MB persistent volume.
