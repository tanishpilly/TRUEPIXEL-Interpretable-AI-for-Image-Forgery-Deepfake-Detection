# TRUEPIXEL — Complete Inference Pipeline Audit (`TRUEPIXEL_INFERENCE_AUDIT.md`)

**Date:** 2026-12-26  
**Workspace:** `C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL`  
**Backups saved prior to edits:** `runtime/backup_before_audit/`

---

## 1. Active Models, Checkpoints & Calibration Verified

| Model | Checkpoint | Verified Version | Arch | Input | Temp `T` (val-only) | Normalization |
| --- | --- | --- | --- | :---: | ---: | --- |
| **CASIA 2.0 ForgeryDetector** | `trained_models/casia_forgery_grouped_v2.pt` | `casia2-efficientnet_b0-grouped-v2-20261226` | `efficientnet_b0` | `224×224` | `1.4713` | ImageNet mean/std |
| **CIFAKE AIGeneratedDetector** | `trained_models/cifake_aigen_best.pt` | `cifake-resnet32-v1-20261226` | `cifake_resnet32` | `32×32` | `0.9790` | `[0.4677,0.4585,0.4133]` / `[0.2328,0.2331,0.2611]` |

Zero weights retrained or modified. V1 rollback (`casia_forgery_best.pt` + `temperature_calibration.json`) remains intact.

---

## 2. End-to-End Trace (Upload → Verdict)

Every step from browser upload to persisted SQLite row and rendered PDF was traced:
1. Frontend `ImageScannerPage.tsx` → `POST /api/analyze` (`multipart/form-data`).
2. `image_io.validate_image_bytes` verifies size/ext/magic bytes; original bytes saved untouched in `runtime/uploads/<id>/original.<ext>`.
3. `load_rgb_image` applies `ImageOps.exif_transpose` and `.convert("RGB")` (consistent RGB, no BGR swap bug).
4. `ForgeryDetector.predict` and `AIGeneratedDetector.predict` BOTH executed cleanly and independently with zero caching or silent skips.
5. **Raw Logit Verification (`scripts/trace_inference_pipeline.py`):**

| Image | Size (ratio) | CASIA Logits `[Au, Tp]` | CASIA cal / raw | `cc` / `pad` | CIFAKE Logits `[Real, AI]` | CIFAKE cal / raw |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `WhatsApp_2.32` | `728×1600` (`0.46`) | `[+0.01, +0.19]` | `0.531` / `0.546` | `0.543` / `0.495` | `[+0.38, -0.55]` | `0.278` / `0.282` (downscaled!) |
| `WhatsApp_2.29` | `900×1600` (`0.56`) | `[-0.25, +0.23]` | `0.582` / `0.619` | `0.563` / `0.151` | `[-0.57, +0.44]` | `0.736` / `0.732` (downscaled!) |
| `test1.png` | `1197×1314` (`0.91`) | `[+0.42, -0.07]` | `0.417` / `0.379` | `0.433` / `0.434` | `[+1.05, -1.57]` | `0.064` / `0.068` (downscaled!) |
| `dbms_poster` | `1024×1536` (`0.67`) | `[+0.07, +0.83]` | `0.627` / `0.682` | `0.497` / `0.449` | `[+1.82, -2.96]` | `0.007` / `0.008` (downscaled!) |
| `D_cifake_real` | `32×32` (`1.00`) | `[+0.77, -0.12]` | `0.353` / `0.291` | `0.353` / `0.353` | `[+2.22, -3.39]` | `0.003` / `0.004` (native!) |
| `E_cifake_fake` | `32×32` (`1.00`) | `[+1.53, -0.84]` | `0.167` / `0.086` | `0.167` / `0.167` | `[-3.00, +3.23]` | `0.998` / `0.998` (native!) |
| `A_casia_auth` | `384×256` (`1.50`) | `[+1.65, -1.53]` | `0.103` / `0.040` | `0.074` / `0.247` | `[+1.19, -1.91]` | `0.041` / `0.043` (downscaled!) |
| `B_casia_splice` | `800×521` (`1.54`) | `[-1.30, +1.47]` | `0.868` / `0.941` | `0.767` / `0.542` | `[+1.97, -2.75]` | `0.008` / `0.009` (downscaled!) |

**Conclusion:** Model loading, RGB conversion, normalization, softmax, and temperature scaling are **all mathematically correct**.
