# TRUEPIXEL V2 — Complete Multimodal Forensics Upgrade Report

**Date:** 2026-12-26  
**Pre-V2 Git Checkpoint Tag:** `pre-v2-checkpoint` (`f892e01`)  
**Version:** `2.0.0`

---

## 1. Status Matrix — Implemented / Partially Implemented / Not Implemented

| Capability | Status | Evidence / Technical Reality |
|---|---|---|
| Existing 13 TRUEPIXEL modules (`CommFor-384`, `CASIA V2`, `CIFAKE`, PixelDNA, X-Ray, DNA Graph, Cross-Exam, Counterfactual, Sandbox, Fusion, Uncertainty, Trust Passport, History, PDF) | **IMPLEMENTED (Preserved)** | Zero weights, thresholds, calibration, or legacy tables altered. V1 regression checks pass. |
| **Generator Attribution** (`POST /api/analyze/generator-attribution`) | **IMPLEMENTED** | Real Apache-2.0 ViT-Base inference (`NYUAD-ComNets/NYUAD_AI-generated_images_detector`), metadata/EXIF/PNG chunk inspection, C2PA context, SynthID honesty, `UNKNOWN / INCONCLUSIVE` threshold + unsupported-generator override. |
| **Video Forensics** (`POST /api/analyze/video`) | **PARTIALLY IMPLEMENTED** (Frame-level + Temporal Heuristics) | Real Apache-2.0 ViT frame-level deepfake detector (`dima806/deepfake_vs_real_image_detection`), OpenCV decoding/metadata, Haar Cascade face crops, inter-frame histogram/luminance temporal consistency, conservative trimmed-median aggregation, PDF export. **Not** an end-to-end 3D VideoMAE/temporal transformer. |
| **Audio Forensics** (`POST /api/analyze/audio`) | **IMPLEMENTED** | Real Apache-2.0 Wav2Vec2 acoustic anti-spoofing (`MelodyMachine/Deepfake-audio-detection-V2`), `soundfile` + stdlib `wave` + `imageio-ffmpeg` decoding to 16 kHz mono, waveform & STFT spectrogram PNGs, acoustic anomaly metrics, sliding 4s windows, silent/short `INCONCLUSIVE`, PDF export. **Never** uses Whisper/ASR. |
| **Central Model Registry** (`GET /api/models/registry`) | **IMPLEMENTED** | 11 entries across eager, lazy-loaded, helper, optional, planned, and unavailable components with real load state, licenses, preprocessing, hardware specs, and limitations. |
| **C2PA Cryptographic Verification** (`backend/forensic/provenance.py`) | **PARTIALLY IMPLEMENTED (Env-dependent)** | Wired to official `c2pa-python` (`c2pa.Reader` manifest + signature validation) and **included in `requirements-prod.txt`** for Linux Docker. On the local Windows 11 machine, `c2pa-python` installed cleanly but Windows Application Control (`WinError 4551`) blocks loading its unsigned `c2pa_c.dll`; runtime reports this exact error honestly instead of spoofing verification. |
| **SynthID Watermark Verification** | **NOT IMPLEMENTED (External Unavailable)** | Explicitly returns `"Verification unavailable for this content or provider."` No official open offline detector exists for arbitrary third-party uploads. |
| **Multi-Signal Candidate Localization** (`backend/forensic/localization.py`) | **IMPLEMENTED (Heuristic)** | Deduplicated bounding boxes merging Noise MAD + ELA + Edge + ORB Copy-Move (`experimental_multi_signal_anomaly_regions`). |
| **Supervised Pixel-Level Segmentation (TruFor / MVSS-Net)** | **NOT IMPLEMENTED (Planned Slot)** | Registered honestly as `planned` pending license clearance & CASIA 2.0 mask benchmarking. Grad-CAM is never presented as pixel-level ground truth. |
| **YOLO Face/Object Tracking (`ultralytics`)** | **NOT IMPLEMENTED (Optional Slot)** | Registered honestly as `not_installed` / `optional_not_for_ai_detection` (AGPL-3.0 licensing noted). Built-in OpenCV Haar Cascade handles frontal face cropping with zero extra dependencies. |

---

## 2. Pretrained Models Selected & Verified

| ID | Hugging Face / Source | Architecture | License | Weight Size | Exact Classes (`id2label`) | Loading Mode |
|---|---|---|---|---|---|---|
| `commfor_ai_detector` | `OwensLab/commfor-model-384` | ViT-S/16 @ 384×384 | MIT | ~88 MB | `real`, `ai_generated` (Val-Platt) | Eager (existing) |
| `forgery_detector` | `trained_models/casia_forgery_grouped_v2.pt` | EfficientNet-B0 + Grad-CAM | Research (CASIA 2.0) | ~16 MB | `authentic`, `tampered` (T=1.4713) | Eager (existing) |
| `ai_generated_detector` | `trained_models/cifake_aigen_best.pt` | CifakeResNet32 (32×32) | Research (CIFAKE) | ~2 MB | `real`, `ai_generated` | Eager (existing) |
| `generator_attribution` | `NYUAD-ComNets/NYUAD_AI-generated_images_detector` | `ViTForImageClassification` (224×224) | **Apache-2.0** | 327.3 MB | `0: dalle`, `1: real`, `2: sd` | Lazy singleton |
| `video_deepfake_detector` | `dima806/deepfake_vs_real_image_detection` (`checkpoint-3571`) | `ViTForImageClassification` (224×224) | **Apache-2.0** | 327.3 MB | `0: Real`, `1: Fake` | Lazy singleton |
| `audio_deepfake_detector` | `MelodyMachine/Deepfake-audio-detection-V2` | `Wav2Vec2ForSequenceClassification` (16 kHz) | **Apache-2.0** | 360.8 MB | `0: fake`, `1: real` | Lazy singleton |

**Preprocessing notes verified live:**
- `NYUAD-ComNets`: Legacy `preprocessor_config.json` uses `"image_processor_type": "ViTFeatureExtractor"`; added `ViTImageProcessor.from_pretrained()` fallback (exact `size=224x224`, `mean=[0.5,0.5,0.5]`, `std=[0.5,0.5,0.5]`).
- `dima806`: Loads `checkpoint-3571` safetensors subfolder automatically.
- `MelodyMachine`: Decodes via `soundfile` → stdlib `wave` → bundled `imageio-ffmpeg`, resamples to 16 kHz mono float32, slices 4s windows with 2s hop.

---

## 3. New API Endpoints & Database Changes

### Database (Strictly Additive)
- New table **`multimodal_investigations`** in `backend/database/models.py` (all 6 existing V1 tables untouched).
- Explicit retention constant: `MEDIA_RETENTION_DAYS = 7` (configurable via `TRUEPIXEL_MEDIA_RETENTION_DAYS`).

### Backend Endpoints (`backend/main.py`)
- `GET /api/models/registry` — Full 11-entry central model registry
- `POST /api/analyze/generator-attribution` — Image attribution (max 15 MB)
- `POST /api/analyze/video?max_frames=12` — Video forensics (MP4/MOV/AVI/MKV/WEBM, max 100 MB)
- `POST /api/analyze/audio` — Audio forensics (WAV/MP3/M4A/FLAC/OGG, max 30 MB)
- `GET /api/multimodal/history` — Filterable V2 case history
- `GET /api/multimodal/{case_id}` — Single V2 dossier
- `DELETE /api/multimodal/{case_id}` — Delete V2 dossier
- `POST /api/multimodal/{case_id}/export?format=pdf|json` & `GET /api/multimodal/{case_id}/download` — ReportLab PDF & JSON export

All heavy V2 endpoints run under the existing `_inference_lock` mutex with explicit `gc.collect()` cleanup.

---

## 4. New & Updated Files

### Backend
- `backend/config.py` (V2 directories, format/size limits, HF repo IDs, `ENABLE_V2_LAZY_MODELS`, `MEDIA_RETENTION_DAYS`, `APP_VERSION="2.0.0"`)
- `backend/forensic/provenance.py` (`c2pa-python` cryptographic verification + honest SynthID status)
- `backend/forensic/localization.py` (multi-signal PixelDNA bounding-region clustering)
- `backend/forensic/image_io.py` (wired `verify_c2pa_bytes`)
- `backend/models/generator_attribution.py`
- `backend/models/video_detector.py`
- `backend/models/audio_detector.py`
- `backend/models/model_registry.py`
- `backend/database/models.py` (added `MultimodalInvestigation`)
- `backend/services/multimodal_service.py` (orchestration + ReportLab multimodal PDF builder)
- `backend/services/investigation_service.py` (attached additive `localization` key)
- `backend/main.py` (added V2 endpoints & lazy singletons)
- `requirements.txt` (`c2pa-python`, `soundfile`, `imageio-ffmpeg`) & `requirements-prod.txt` (`c2pa-python`)
- `scripts/test_v2_multimodal.py` (25-check automated test suite)

### Frontend (Swiss Graphite / Ivory / Copper System Preserved)
- `frontend/src/types/forensics.ts` (added `LocalizationSummary`, `MultimodalCase`, `RegistryModel`, 4 new `PageId` values)
- `frontend/src/services/api.ts` (added V2 client methods + URL hydration)
- `frontend/src/pages/GeneratorAttributionPage.tsx` (**new**)
- `frontend/src/pages/VideoForensicsPage.tsx` (**new**)
- `frontend/src/pages/AudioForensicsPage.tsx` (**new**)
- `frontend/src/pages/ModelRegistryPage.tsx` (**new**)
- `frontend/src/pages/TrustPassportPage.tsx` (upgraded with real C2PA verification status, claim generator/signer, SynthID honesty, and localization status)
- `frontend/src/pages/ImageScannerPage.tsx` (added `Generator Attribution` & `Trust Passport` deep-dive links)
- `frontend/src/App.tsx` (added 4 V2 routes/nav items while preserving all 13 existing modules)

---

## 5. Verification & Test Results

- **Python Syntax Check (`py_compile`):** `exit 0` across all 13 new/modified Python files.
- **Frontend Production Build (`npm.cmd run build`):** `exit 0` in `6.63s` (`dist/assets/index-BrRGns-h.js`, `dist/assets/index-s_Q-an9s.css`).
- **Automated Test Suite — Isolated Disabled-Lazy Mode (`TRUEPIXEL_ENABLE_V2_MODELS=0`):** **`25/25 PASSED`** (`reports/v2_test_results.json`).
- **Automated Test Suite — Real Hugging Face Pretrained Weights (`TRUEPIXEL_TEST_REAL_HF=1`):** **`25/25 PASSED`** (`reports/v2_test_results_real_hf.json`):
  - `NYUAD-ComNets/NYUAD_AI-generated_images_detector`: loaded 200/200 tensors, real forward pass completed (Midjourney metadata properly forced `UNKNOWN / INCONCLUSIVE`).
  - `dima806/deepfake_vs_real_image_detection`: loaded 200/200 tensors (`checkpoint-3571`), 8-frame MP4 analysis + temporal metrics + valid PDF (`9,883` bytes).
  - `MelodyMachine/Deepfake-audio-detection-V2`: loaded 215/215 tensors, scored synthetic sine WAV at `0.9788` (`LIKELY SYNTHETIC / AI-GENERATED AUDIO`), waveform/spectrogram PNGs + valid PDF (`62,841` bytes).
  - Edge cases verified: corrupt/invalid image/video/audio → `HTTP 400`, unsupported extensions → `HTTP 400`, 2-frame short video → `INCONCLUSIVE`, silent WAV → `INCONCLUSIVE`, 0.25s short WAV → `INCONCLUSIVE`, 44.1 kHz stereo WAV → resampled to 16 kHz mono.
  - V1 regression: `/api/health` (`v=2.0.0`), `/api/models/status` (all 3 models loaded), `/api/analyze/sample (au_1)` (`REAL IMAGE`, `provenance` & `localization` present).

---

## 6. Deployment & Hardware Requirements

- **Local Workstation (CPU):** Works with all 3 new lazy HF models (`~1.0 GB` cached weights in `~/.cache/huggingface/hub/`). Recommended **≥ 8 GB system RAM** for comfortable multimodal sessions.
- **Railway 1 GB Production Container (`https://truepixel-backend-production.up.railway.app`):**
  - Existing 3 eager image models already occupy **`~703 MB / 953 MiB`**.
  - Set **`TRUEPIXEL_ENABLE_V2_MODELS=0`** on Railway (applied) so production **never** OOMs trying to load 327–361 MB ViT/Wav2Vec2 weights inside 1 GB RAM.
  - To enable live cloud V2 multimodal inference on Railway/Render/cloud GPU: upgrade container memory to **≥ 4 GB RAM** (or GPU instance), install `transformers`, `soundfile`, `imageio-ffmpeg` in `requirements-prod.txt`, and set `TRUEPIXEL_ENABLE_V2_MODELS=1`.
- **Vercel Frontend (`https://truepixel-seven.vercel.app/`):** Auto-deploys cleanly from `main`; all V2 pages work immediately with the existing `VITE_API_BASE_URL`.

---

## 7. Key Scientific Limitations

1. **Generator Attribution (`NYUAD-ComNets`)** only recognizes `DALL-E`, `Stable Diffusion`, and `Real`. Out-of-distribution inputs (including random noise, digital graphics, or unsupported generators like Midjourney/FLUX/Imagen) can receive high probability for one of those 3 classes unless metadata hints trigger abstention.
2. **Video Forensics** is a frame-level ViT classifier paired with heuristic temporal metrics — not a 3D spatio-temporal video transformer.
3. **Audio Forensics** is tuned for English/general synthetic speech anti-spoofing; zero-shot voice cloners, music, telephony codecs, and background noise degrade reliability.
4. **C2PA Verification** on Windows 11 local runtime is blocked by Application Control (`WinError 4551`) for `c2pa_c.dll`; verify signed assets inside Linux Docker for cryptographic chain validation.
5. **No universal detector:** AI-generated detection, generator attribution, manipulation detection, video deepfake detection, audio synthetic-speech detection, and provenance verification remain strictly independent forensic signals.
