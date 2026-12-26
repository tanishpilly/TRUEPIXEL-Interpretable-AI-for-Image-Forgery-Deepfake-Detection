# TRUEPIXEL — Fix & Regression Verification Report (`TRUEPIXEL_FIX_REPORT.md`)

**Date:** 2026-12-26 | **Raw Regression JSON:** [`TRUEPIXEL_REGRESSION_RESULTS.json`](TRUEPIXEL_REGRESSION_RESULTS.json)

## 1. Minimal, Justified Changes Applied (Zero Weight Changes)

- **`backend/models/forgery_detector.py`**: Added explicit `domain_status` (`in_domain` | `aspect_ratio_shift` | `out_of_domain_upscaled`) and `input_size_orig`.
- **`backend/models/ai_generated_detector.py`**: Added explicit `domain_status` (`in_domain` | `out_of_domain_downscaled`).
- **`backend/forensic/evidence_fusion.py`**:
  - Strictly separated in-domain vs out-of-domain predictions.
  - Excluded out-of-domain `CIFAKE` (`>64 px`) from verdict gating, `dual_positive_overlap`, and `supporting`/`contradictory` vote counts (logged transparently in `neutral_notes`).
  - Allowed in-domain `CIFAKE` (`32×32`) to decide native `32×32` inputs without being overruled by 7×-upscaled `CASIA`.
  - Fixed the short-circuiting borderline bug and broken f-string; generated **image-specific explanations** reporting exact `P(tampered)`, aspect-ratio shift, PixelDNA residual score, and why out-of-domain `CIFAKE` was excluded.
  - Added structured `score_breakdown` shared across API, UI, and PDF.
- **`backend/services/report_pdf.py`**: Updated Sections 4–5 table to display explicit `Domain`, `P(pos) | P(neg)`, and `Raw Softmax`.
- **`frontend/src/pages/ImageScannerPage.tsx`**, **`HistoryAndReportsPages.tsx`**, **`CommandCenterPage.tsx`**:
  - Added `IN DOMAIN`, `ASPECT SHIFT`, and muted `OUT OF DOMAIN` badges.
  - Displayed both class probabilities explicitly (`Tampered: X% | Authentic: Y%`, `AI-Gen: X% | Real: Y%`) plus PixelDNA residual/copy-move strip and uncertainty level.
- **`backend/tests/test_cifake_integration.py`**: Updated fusion domain-exclusion assertion to verify out-of-domain `CIFAKE` does not override in-domain `CASIA`.

## 2. Before vs After Behaviour

| Case | Before Fix | After Fix |
| --- | --- | --- |
| `D_cifake_real.jpg` (`32×32`) | `Inconclusive` (generic string; blocked by upscaled CASIA `0.353`) | **`Likely authentic`** (`In-domain CIFAKE P(real)=0.997; CASIA 7× upscaled excluded`) |
| `E_cifake_fake.jpg` (`32×32`) | `Likely AI-generated` (`0.998`) | **`Likely AI-generated`** (`In-domain CIFAKE P(ai_gen)=0.998`) |
| `WhatsApp_2.32` (`728×1600`) | `Inconclusive` + generic `"insufficient evidence"` string | **`Inconclusive`** + **exact explanation**: borderline `0.531`, aspect ratio `2.20:1` vs `1.5:1`, low PixelDNA `0.24`, CIFAKE `0.278` excluded |
| `dbms_poster` (`1024×1536`) | `Inconclusive` + generic string; CIFAKE `0.7% real` unmuted | **`Inconclusive`** + **exact explanation** + `OUT OF DOMAIN` muted CIFAKE badge |
| `test1.png` (`1197×1314`) | `Inconclusive` + generic string | **`Inconclusive`** + **exact explanation**: borderline `0.417`, PixelDNA `0.51`, CIFAKE `0.064` excluded |
| `A_casia_authentic`, `B_splicing`, `C_copymove` | `Likely authentic`, `Likely manipulated`, `Likely manipulated` | Preserved identically (`0.103`, `0.868`, `0.812`) with cleaner caveats |
| `J_invalid_image` | HTTP `400` | HTTP `400` |

## 3. Verification Results
- `test_truepixel.py`: **5/5 PASS**
- `test_cifake_integration.py`: **4/4 PASS**
- `scripts/run_regression_matrix.py`: **10/10 cases (A–J) PASS**
- PDF binary text check (`TPX-44D22A8870_forensic_report.pdf`): **PASS** (explicit `out_of_domain_downscaled` and `aspect_ratio_shift` confirmed)
- Frontend build (`tsc && vite build`): **PASS** (`5.74s`, zero TS errors)

## 4. Remaining Limitations (Honest)
- `CASIA V2` (`EfficientNet-B0`, `384×256`–`800×600` natural photos) has limited reliability on modern portrait WhatsApp screenshots, graphic posters, and heavily recompressed social-media images — **returning `Inconclusive` on borderline scores is the correct, honest behaviour**.
- `CIFAKE` (`32×32` SD v1.4) **cannot** detect modern high-resolution AI generators (Midjourney, Flux, DALL-E 3, Imagen). A dedicated high-resolution synthetic-image dataset (e.g., complete GenImage) is required for that capability.
- `Grad-CAM` remains a coarse model attention map, not pixel-level manipulation localization.
