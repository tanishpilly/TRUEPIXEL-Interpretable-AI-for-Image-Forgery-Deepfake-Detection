# TRUEPIXEL — Final Live Demo Readiness Report

**Prepared:** 2026-12-26  
**Project Root:** `C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL`  
**Companion Deliverables:**
- [`DEMO_SAMPLE_MANIFEST.md`](DEMO_SAMPLE_MANIFEST.md)
- [`FINAL_DEMO_TEST_RESULTS.json`](FINAL_DEMO_TEST_RESULTS.json)
- Fresh verified PDF dossier: `runtime/reports/TPX-E5BE669F7F_forensic_report.pdf` (**7,341,567 bytes**, 3 pages)

---

## 1. Active Model & Rollback Verification

| Role | Active Model Version | Architecture | Checkpoint Path | Val-Only Cal `T` | Rollback Status |
| --- | --- | --- | --- | ---: | --- |
| **Manipulation Detection (Default)** | `casia2-efficientnet_b0-grouped-v2-20261226` | `EfficientNet-B0` (`224×224`) | `trained_models/casia_forgery_grouped_v2.pt` | `1.4713` (`casia_v2_temperature_calibration.json`) | **V1 intact** (`trained_models/casia_forgery_best.pt`, `USE_FORGERY_V2 = True` in `backend/config.py`) |
| **AI-Generated Detection (Default)** | `cifake-resnet32-v1-20261226` | `CifakeResNet32` (`32×32`) | `trained_models/cifake_aigen_best.pt` | `0.9790` (`cifake_temperature_calibration.json`) | Independent service; returns `unavailable` if missing (never substitutes CASIA) |

Verified directly via live `GET /api/models/status` on `http://127.0.0.1:8000` (`rollback_v1_available: true`).

---

## 2. Prepared Untouched-Test Demo Samples (`runtime/demo_samples/`)

Zero training images used. Every CASIA sample is drawn from the **untouched V2 zero-leakage source-grouped test split** (`n=1,863`). Every CIFAKE sample is drawn from the **official CIFAKE test split**.

- `A_casia_authentic.jpg` (`384×256`, `Au_txt_00096.jpg`)
- `B_casia_splicing.png` (`800×521`, `Tp_D_NRN_S_N_nat20020_nat20023_01524.tif` + `B_casia_splicing_gt_mask.png`)
- `C_casia_copymove.png` (`800×521`, `Tp_S_NNN_S_B_nat20020_nat20020_02220.tif` + `C_casia_copymove_gt_mask.png`)
- `D_cifake_real.jpg` (`32×32`, `0000 (10).jpg`)
- `E_cifake_fake.jpg` (`32×32`, `0 (10).jpg`)
- `F_casia_ambiguous.jpg` (`637×387`, `Tp_D_CRN_S_N_ani10184_ani10206_12421.jpg` + `F_casia_ambiguous_gt_mask.png`)

*(Note: `.tif` sources were saved as lossless PNG copies so drag-and-drop works seamlessly in every browser; original datasets remain untouched.)*

---

## 3. Final 8-Case Demo Verification Matrix (`A`–`H`)

| Case | Investigation ID | CASIA V2 | CIFAKE (32×32) | Final Verdict | Uncertainty Flags | Status |
| --- | --- | ---: | ---: | --- | --- | :---: |
| **A. Authentic (`Au`)** | `TPX-CB1A5F7BD7` | `0.1031` (`authentic`) | `0.0407` (`real`) | **`Likely authentic`** | `cifake_resolution_mismatch`, `no_validated_pixel_localization` | PASS |
| **B. Splicing (`Tp_D`)** | `TPX-E5BE669F7F` | **`0.8676`** (`tampered`) | `0.0080` (`real`) | **`Likely manipulated`** | `cifake_resolution_mismatch`, `lossless_ela_caveat`, `no_validated_pixel_localization`, `detector_forensics_divergence` | PASS |
| **C. Copy-Move (`Tp_S`)** | `TPX-06490E84C7` | **`0.8124`** (`tampered`) | `0.0062` (`real`) | **`Likely manipulated`** | `cifake_resolution_mismatch`, `lossless_ela_caveat`, `no_validated_pixel_localization`, `detector_forensics_divergence` | PASS |
| **D. CIFAKE REAL** | `TPX-2A23344520` | `0.3531` (`authentic`) | **`0.0032`** (`real`) | **`Inconclusive`** *(honest!)* | `borderline_forgery_score`, `low_resolution`, `no_validated_pixel_localization` | PASS |
| **E. CIFAKE FAKE** | `TPX-392D092A2D` | `0.1669` (`authentic`) | **`0.9983`** (`ai_generated`) | **`Likely AI-generated`** | `low_resolution`, `no_validated_pixel_localization` | PASS |
| **F. Ambiguous (`Tp_D`)** | `TPX-BD6E6B03C5` | **`0.5082`** (`tampered`) | `0.6741` (`ai_generated`) | **`Inconclusive`** | `borderline_forgery_score`, `cifake_resolution_mismatch`, `no_validated_pixel_localization` | PASS |
| **G. Invalid Upload** | — | — | — | HTTP `400` rejected | — | PASS |
| **H. Missing Weights** | Isolated check | `unavailable` | `unavailable` | Graceful fallback | No cross-model substitution | PASS |

- **Cross-Examination on `B_splicing_casia` (`TPX-E5BE669F7F`):** `stability = 0.9741`, `0` flips across 9 perturbations, Grad-CAM `loc_stability = 0.986`.
- **SQLite Persistence:** Verified `6/6` demo cases stored (`20` total DB rows).
- **PDF Audit (`pypdf`):** `TPX-E5BE669F7F_forensic_report.pdf` (`7.34 MB`, 3 pages) confirmed to contain exact investigation ID, full 64-char SHA-256, `casia2-efficientnet_b0-grouped-v2-20261226`, `cifake-resnet32-v1-20261226`, Cross-Examination, Uncertainty, Limitations, and `"distinct tasks"` caveat.
- **Media URLs:** `6/6` original + Grad-CAM + PixelDNA overlay URLs returned `HTTP 200`.

---

## 4. Exact Startup Commands & Manual Steps
```powershell
# Recommended one-click launcher (opens both Backend :8000 and Frontend :5173)
& "C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL\start_truepixel.ps1"

# Verify manually in browser:
#   Frontend: http://127.0.0.1:5173
#   Backend : http://127.0.0.1:8000/api/health
```
> **Verification scope transparency:** All backend endpoints, real multipart uploads, model inference, SQLite persistence, PDF text extraction, media HTTP checks, PowerShell AST syntax, and Vite/TypeScript production build were verified programmatically. Automated headless-browser clicking of the live Vite UI was **not** available in this environment — do one quick manual click-through of `http://127.0.0.1:5173` before going on stage.

---

## 5. Recommended Dashboard Navigation Order (3-Minute Live Demo)

| Time | Page / Action | Demo File / Talking Point |
| --- | --- | --- |
| **0:00–0:30** | **Command Center** | *"Don't Just Detect. Investigate. Verify. Explain."* Show live status of both independent models (`CASIA V2 EfficientNet-B0` zero-leakage grouped split + `CIFAKE CifakeResNet32`), real metrics, and honest Grad-CAM localization audit (`IoU = 0.085`). |
| **0:30–1:15** | **Image Scanner → Forensic X-Ray** | Upload `B_casia_splicing.png` (`runtime/demo_samples/`). Show CASIA V2 **`86.8% tampered`**, CIFAKE `0.8% real` → **`Likely manipulated`**. Open **Forensic X-Ray**, adjust opacity slider, emphasize Grad-CAM is a *model attention map*, NOT pixel-level proof. |
| **1:15–1:50** | **Image Scanner** | Upload `E_cifake_fake.jpg` (`32×32`). Show **CIFAKE `99.8% ai_generated`** while **CASIA V2 `16.7% authentic`** → **`Likely AI-generated`**. Briefly mention `32×32` SD v1.4 scope & resolution-mismatch flag on high-res uploads. |
| **1:50–2:30** | **PixelDNA → Cross-Exam → Evidence DNA Graph → Uncertainty Shield** | Show 6 PixelDNA checks (correlated residuals grouped to prevent double-counting). Show `F_casia_ambiguous.jpg` triggering **`Inconclusive`** (`CASIA = 0.508`). Click nodes on the live **Evidence DNA Graph**. |
| **2:30–3:00** | **History → Trust Passport → PDF Reports** | Open persisted SQLite history, copy exact **SHA-256** fingerprint, and download the 3-page PDF dossier (`TPX-E5BE669F7F_forensic_report.pdf`) containing both model versions, Cross-Examination, uncertainty flags, and limitations. |

---

## 6. Known Limitations to Mention Honestly
- **CASIA V2 (`EfficientNet-B0`):** Untouched grouped test `n=1,863` → Acc `71.5%`, F1 `0.685`, AUC `0.786`, Copy-Move recall `80.4%`, ECE `0.067`. Generalization to modern social-media/Photoshop edits outside CASIA 2.0 is unverified.
- **Grad-CAM:** Coarse `7×7` model attention map (`IoU = 0.085` on V1 audit) — never claim pixel-level ground-truth forgery localization.
- **CIFAKE:** Native `32×32` CIFAR-10 vs Stable Diffusion v1.4 domain (`94.35%` acc, `0.9867` AUC on 20k official test set). Does not generalize to modern high-res generators (Midjourney, Flux, DALL-E 3).
- **C2PA:** Container byte-marker scan only, not cryptographic certificate verification.
- **GenImage (`imagenet_glide-009.z01`):** Incomplete multipart archive preserved untouched.
