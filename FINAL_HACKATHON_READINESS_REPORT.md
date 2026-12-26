# TRUEPIXEL — Final Hackathon Readiness Report

**Tagline:** *Don't Just Detect. Investigate. Verify. Explain.*  
**Date:** 2026-12-26  
**Project Root:** `C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL`

---

## 1. Final Architecture

- **Frontend (`frontend/`)**: React 18 + Vite 6 + TypeScript + Tailwind CSS + Framer Motion + Recharts (13 interactive pages; production build verified cleanly in `5.81s`).
- **Backend (`backend/`)**: FastAPI + Uvicorn + Pydantic + SQLAlchemy + SQLite (`runtime/truepixel.db`) + ReportLab PDF generator.
- **Two Strictly Independent ML Services (`backend/models/`)**:
  1. **`ForgeryDetector`** (`trained_models/casia_forgery_best.pt`, `casia2-resnet18-v1-20261226`): ImageNet-pretrained `ResNet18` (224×224), trained on CASIA 2.0 (`Au` vs `Tp`), validation-only Temperature Scaling (`T = 3.4383`), Grad-CAM (`layer4[-1]`).
  2. **`AIGeneratedDetector`** (`trained_models/cifake_aigen_best.pt`, `cifake-resnet32-v1-20261226`): Native `32×32` `CifakeResNet32` (`1,007,650` params), trained on CIFAKE (`REAL` vs `FAKE`), validation-only Temperature Scaling (`T = 0.9790`).
- **Forensic & Explainability Engines (`backend/forensic/`)**:
  - `pixel_dna.py`: 6 independent checks (Noise residual, ELA compression + 8×8 blockiness, Metadata/EXIF/AI-chunks, Edge/sharpness variance, ORB Copy-Move clustering, SHA-256/dHash/entropy integrity).
  - `cross_exam.py`: 9 controlled perturbations (`JPEG Q85/65/45`, `resize 75%/50%`, `blur σ0.8/1.5`, `crop 90%/80%`) with reproducible stability formula and Grad-CAM cosine similarity.
  - `counterfactual.py`: Click-and-drag region masking comparing 4 strategies (`blur`, `mean_fill`, `noise_fill`, `gray_patch`).
  - `sandbox.py`: Controlled live demos (`copy_move`, `paste_object`, `remove_region` Telea inpainting, `compress`) tagged `sandbox_generated`.
  - `evidence_fusion.py`: Anti-double-counting grouped residual family, **Uncertainty Shield** (`Inconclusive` abstention), and live **Evidence DNA Graph**.
- **Datasets Preserved Untouched**:
  - **CASIA 2.0** (`archive (5).zip` → `datasets/CASIA2/`): 7,491 `Au`, 5,123 `Tp`, 5,123 GT masks (4,981 exact matches), 0 corrupt.
  - **CIFAKE** (`archive (6).zip` → `datasets/CIFAKE/`): 50k/50k train, 10k/10k official test (all 32×32 RGB JPEG), 0 corrupt.
  - **GenImage** (`imagenet_glide-009.z01`): Incomplete multipart segment preserved untouched and documented honestly.

---

## 2. Bugs Found & Fixed During Final Audit

1. **`backend/forensic/evidence_fusion.py`**: Updated stale `"raw model score ... (uncalibrated softmax)"` label to accurately show `"val-calibrated score (raw softmax ...)"` and updated `probability_policy` to explicitly document CASIA + CIFAKE separation and temperature scaling.
2. **`backend/services/investigation_service.py`**: Replaced stale `"GenImage archive incomplete"` error message on `AIGeneratedDetector` cross-exam check with `"CIFAKE"`.
3. **`frontend/src/pages/CommandCenterPage.tsx`**: Replaced literal markdown backticks in dataset status cards with styled `<code>` elements.
4. **`start_truepixel.ps1`**: Increased backend warm-up wait from `2s` → `6s` for PyTorch cold start and verified PowerShell AST syntax cleanly.

---

## 3. Verified Live Test Matrix (`scripts/final_readiness_check.py`)

| Test Case | Dimensions | CASIA (val-cal) | CIFAKE (32×32) | Final Verdict | SHA-256 Match | Uncertainty Flags |
| --- | :---: | ---: | ---: | --- | :---: | --- |
| `au_1` (CASIA Authentic) | `384×256` | `0.2940` (`authentic`) | `0.3058` (`real`) | **`Likely authentic`** | Yes | `cifake_resolution_mismatch`, `no_validated_pixel_localization` |
| `tp_1` (CASIA Tampered) | `800×600` | `0.7945` (`tampered`) | `0.9879` (`ai_generated`) | **`Likely manipulated`** | Yes | `cifake_resolution_mismatch`, `dual_positive_overlap`, `no_validated_pixel_localization` |
| `tp_2` (Ambiguous / Borderline) | `384×256` | `0.5361` (`tampered`) | `0.0374` (`real`) | **`Inconclusive`** (`high`) | Yes | `borderline_forgery_score`, `cifake_resolution_mismatch`, `no_validated_pixel_localization` |
| `cifake_real_1` (CIFAKE Real) | `32×32` | `0.1181` (`authentic`) | `0.0032` (`real`) | **`Likely authentic`** | Yes | `low_resolution`, `lossless_ela_caveat`, `no_validated_pixel_localization` |
| `cifake_fake_1` (CIFAKE AI-Gen) | `32×32` | `0.0841` (`authentic`) | `0.9983` (`ai_generated`) | **`Likely AI-generated`** | Yes | `low_resolution`, `lossless_ela_caveat`, `no_validated_pixel_localization` |

### Automated Checks Executed
- `backend/tests/test_truepixel.py`: **5/5 PASS**
- `backend/tests/test_cifake_integration.py`: **4/4 PASS**
- Missing-checkpoint graceful fallback: **PASS** (both `ForgeryDetector` and `AIGeneratedDetector` independently return `unavailable`)
- Invalid image bytes rejected (`HTTP 400`) on `/api/analyze`, `/api/analyze/forgery`, `/api/analyze/ai-generated`: **PASS**
- SQLite persistence verified across all 5 matrix cases (`9` total records): **PASS**
- PDF binary text audit via `pypdf` (`3` pages): **PASS** (verified investigation ID, full 64-char SHA-256, `casia2-resnet18-v1-20261226`, `cifake-resnet32-v1-20261226`, and `"distinct tasks"` caveat)
- Media & overlay URLs returned `HTTP 200` (`6/6` checked on `tp_1`, zero broken previews): **PASS**
- `start_truepixel.ps1` PowerShell AST syntax check: **PASS**
- Frontend production build (`tsc && vite build`): **PASS** (`5.81s`, zero TS errors)

> **Honest verification note:** Interactive browser clicking (visual DOM inspection & console log capture inside Chrome/Edge) was **not** automated in this headless sandbox; all UI pages were audited statically via source inspection, TypeScript compilation, Vite bundling, and live API/media HTTP verification.

---

## 4. Known Honest Limitations
1. **CASIA 2.0 source-photo leakage:** Audit (`reports/audit/MODEL_RELIABILITY_AUDIT.md`) proved `75/270` (`27.8%`) test images share a source photo ID with training. Current metrics (`67.4%` acc, `0.749` AUC) remain preliminary until source-ID grouped-split retraining.
2. **Grad-CAM is attention, not pixel segmentation:** Across all 134 matched tampered test images, `mean IoU = 0.0850`, `mean Dice = 0.1326`, `pointing_game = 14.18%` (vs `10.24%` random baseline).
3. **CIFAKE domain & leakage limits:** `94.35%` acc / `0.9867` AUC applies strictly to `32×32` CIFAR-10 vs Stable Diffusion v1.4 images (and official CIFAKE contains `378` MD5 train/test overlaps). High-resolution uploads are downscaled to `32×32` and explicitly flagged `cifake_resolution_mismatch`.
4. **C2PA verification:** Container byte-marker scan only, not cryptographic certificate verification.
5. **GenImage (`imagenet_glide-009.z01`):** Incomplete multipart archive; preserved untouched.

---

## 5. Exact Launch Commands
```powershell
# Recommended one-click launcher
& "C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL\start_truepixel.ps1"

# Or two separate terminals:
# Terminal 1 — FastAPI Backend
cd "C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — React Frontend
cd "C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL\frontend"
npm.cmd run dev
```
Open **http://127.0.0.1:5173** in your browser.

---

## 6. 3-Minute Live Demo Sequence for Judges
1. **Command Center (20s):** Show verified dataset cards (`CASIA 2.0`, `CIFAKE`, honest incomplete `GenImage`), real held-out metrics, confusion matrix, and the honest Grad-CAM localization audit (`IoU = 0.085`).
2. **Image Scanner — `cifake_fake_1` (25s):** Scan a native `32×32` AI-generated image → **CIFAKE flags `ai_generated` (99.8%)**, **CASIA says `authentic` (8.4%)** → verdict **`Likely AI-generated`**.
3. **Image Scanner — `tp_1` (30s):** Scan an `800×600` CASIA tampered photo → **CASIA flags `tampered` (79.5%, val-calibrated)**; **CIFAKE false-positives on downscale** — highlight how **Uncertainty Shield automatically emits `cifake_resolution_mismatch`**!
4. **Image Scanner — `tp_2` + Uncertainty Shield (20s):** Show borderline score `0.536` → system abstains with **`Inconclusive`** instead of guessing.
5. **Forensic X-Ray + PixelDNA (25s):** Toggle Grad-CAM attention map, ELA/Noise/Copy-Move overlays, and the real **CASIA GT Mask** tab with opacity slider.
6. **Cross-Examination Lab + Evidence DNA Graph (35s):** Run 9 perturbations live, then click nodes on the dynamically generated graph to inspect source, polarity, model version, and limitations.
7. **Manipulation Sandbox + PDF Report (25s):** Apply live `copy_move` tagged `sandbox_generated`, then export the 14-section PDF dossier showing SHA-256 and both independent model versions.

---

## 7. Five Tough Technical Questions Judges May Ask (With Honest Answers)
1. **"Why is your CASIA accuracy only 67.4% while CIFAKE is 94.3%?"**  
   *We deliberately applied random JPEG recompression augmentation to both `Au` and `Tp` so CASIA wouldn't cheat on `Au=JPEG` vs `Tp=TIF` format bias, AND we evaluated CIFAKE on its native `32×32` SD v1.4 domain where synthetic cues are much easier — we never inflate or merge metrics across unrelated tasks.*
2. **"Does your own audit show leakage?"**  
   *Yes — and we caught it ourselves. MD5 overlap was zero, but CASIA source-ID overlap hit 27.8% (`75/270` test images), and official CIFAKE contains `378` exact MD5 overlaps. We documented both transparently and flagged group-split retraining as P0.*
3. **"Can Grad-CAM prove which exact pixels were tampered?"**  
   *No. Our audit across all 134 matched tampered test masks measured `IoU = 0.085` and `14.2%` pointing-game hit rate (vs `10.2%` random). That is why every UI badge and PDF report explicitly separates model attention maps from pixel-level segmentation.*
4. **"If Cross-Examination shows 0.99 stability, does that prove the prediction is right?"**  
   *No. Our 12-image audit proved a confidently wrong false positive (`Au_sec_20092.jpg`, `0.924`) stayed `0.979` stable. Cross-Examination detects **fragile, borderline predictions** — not ground truth.*
5. **"Why did CIFAKE flag a real high-res CASIA photo as AI-generated?"**  
   *Because CIFAKE was trained exclusively on `32×32` images; downscaling an `800×600` photo destroys real camera statistics. Our Uncertainty Shield explicitly detects this (`cifake_resolution_mismatch`) and prevents blind trust or silent probability averaging.*
