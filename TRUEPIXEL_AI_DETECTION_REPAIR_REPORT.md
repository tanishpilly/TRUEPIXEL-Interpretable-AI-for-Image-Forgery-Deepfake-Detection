# TRUEPIXEL — AI Image Detection Repair Report

**Date:** 2026-12-26  
**Project Directory:** `C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL`  
**Backup Created Before Editing:** `backups/pre_commfor_repair_20261226_155118/` (`backend/`, `frontend/src/`, `truepixel.db`)  
**Status:** **COMPLETE & VERIFIED LIVE** (Backend reloaded + Frontend rebuilt & live HMR verified + 3/3 test suites pass + 11/11 live E2E cases pass)

---

## 1. Root Causes Identified

1. **No High-Resolution AI-Generated Detector in the Live Pipeline:**  
   `backend/models/ai_generated_detector.py` only loaded `CIFAKE ResNet32` (trained strictly on `32×32` CIFAR-10 vs. Stable Diffusion v1.4). For every normal upload (`> 64 px`), it downscaled the image to `32×32`, got marked `OUT OF DOMAIN`, and was excluded from the verdict.
2. **CASIA V2 (Manipulation Detector) Was Answering the Wrong Question:**  
   Without a high-resolution AI detector, `evidence_fusion.py` fell back solely to `CASIA V2` (trained for splicing/copy-move editing on mostly `384×256` landscape photos). As shown in the live E2E table below, **all four user uploads** (`WhatsApp_2.32`, `WhatsApp_2.29`, `test1.png`, `dbms_poster`) had `CASIA V2` scores inside the `0.417–0.627` borderline band — forcing nearly every modern upload to **`Inconclusive`**!
3. **Confusing / Coupled Verdict Labels:**  
   The old UI and fusion layer blended manipulation verdicts (`Likely manipulated`, `Likely authentic`) with AI-generation verdicts (`Likely AI-generated`), making real edited photos and modern AI-generated images hard to interpret.

---

## 2. Solution & Model Architecture

We promoted **`OwensLab/commfor-model-384`** (*Community Forensics*, CVPR 2025, MIT license, `87.3 MB`) to be TRUEPIXEL's **primary high-resolution AI-generated image detector** — reading strictly **read-only** from `candidate_models/commfor-model-384/` without modifying or overwriting the original candidate files or any existing checkpoints.

### Independent 3-Detector Architecture

| Detector | Role | Architecture / Checkpoint | Domain |
|---|---|---|---|
| **`CommForAIDetector`** (`commfor_ai_detector`) | **Primary High-Res AI-Generated Detector** | ViT-S/16 @ `384×384` (`candidate_models/commfor-model-384/model.safetensors`, `commfor-vit-s16-384-cvpr2025-platt-v1`) | `min(w, h) ≥ 128 px` (`caution_upscaled` for `128–383 px`; `in_domain` for `≥ 384 px`) |
| **`AIGeneratedDetector`** (`ai_generated_detector`) | **Low-Res / Secondary Reference AI Detector** | `CifakeResNet32` (`trained_models/cifake_aigen_best.pt`, `cifake-resnet32-v1-20261226`) | Native `32×32` (`max(w, h) ≤ 64 px`; `OUT OF DOMAIN` reference only for high-res) |
| **`ForgeryDetector`** (`forgery_detector`) | **Separate Manipulation Detector (Never Merged)** | `EfficientNet-B0` (`trained_models/casia_forgery_grouped_v2.pt`, `casia2-efficientnet_b0-grouped-v2-20261226`) | Natural photos (splicing/copy-move editing check ONLY) |

### Exact Verified `CommFor-384` Preprocessing
Replicated verbatim from `JeongsooP/Community-Forensics` (`dataloader.py`, `models.py`):
1. `ImageOps.exif_transpose(pil_img).convert("RGB")`
2. `transforms.Resize(440, interpolation=transforms.InterpolationMode.BILINEAR)`
3. `transforms.CenterCrop(384)`
4. `transforms.ToTensor()` (`float32`, `[0.0, 1.0]`)
5. `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`
6. `ViT-S/16` forward → single logit (`0 = real`, `1 = ai_generated`, verified)
7. `raw_p = sigmoid(logit)`
8. `platt_p = sigmoid(a * logit + b)` using **validation-only** parameters from `commfor_val_calibration.json` (`a = 0.4952, b = 1.8049`, fitted strictly on disjoint `AIGIBench` validation split — **never** fit on test data).

---

## 3. Classification & Fusion Logic

Primary classification is strictly one of:
- **`REAL IMAGE`** — in-domain AI detector calibrated score **`≤ 0.35`**
- **`INCONCLUSIVE`** — score in **`0.35–0.65`** uncertainty band, missing primary AI detector, or resolution gap (`65–127 px`)
- **`AI-GENERATED IMAGE`** — in-domain AI detector calibrated score **`≥ 0.65`**

**Task Separation Guarantees:**
- **Never merges incompatible probabilities:** `CASIA V2` manipulation probability is reported independently under `manipulation_finding` and its own UI card.
- **Manipulated real photos stay `REAL IMAGE` on AI-generation origin:** e.g., `B_casia_splicing.png` returns **`REAL IMAGE`** (`CommFor-384 = 0.273`) + separate **`Manipulation Findings: Edited/Tampered 86.8%`**.
- **Missing weights never fabricate scores** or substitute `CASIA V2` for AI-generation detection.

---

## 4. Files Created & Modified

### Created
- [backend/models/commfor_ai_detector.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/backend/models/commfor_ai_detector.py)
- [backend/tests/test_commfor_integration.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/backend/tests/test_commfor_integration.py)
- [scripts/verify_live_repair_e2e.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/scripts/verify_live_repair_e2e.py)
- [reports/live_repair_e2e_results.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/live_repair_e2e_results.json)

### Modified
- [backend/config.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/backend/config.py) — added read-only `COMMFOR_*` path constants.
- [backend/services/investigation_service.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/backend/services/investigation_service.py) — stores `commfor_ai_detector` alongside existing detectors (no DB schema migration needed).
- [backend/main.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/backend/main.py) — loads `commfor_detector`, updates `/api/health`, `/api/models/status`, `/api/models/reload`, auto-routes `/api/analyze/ai-generated` (`?model=auto|commfor|cifake`), adds `ai_score`/`ai_label`/`ai_detector` to `/api/history`.
- [backend/forensic/evidence_fusion.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/backend/forensic/evidence_fusion.py) — clean `REAL IMAGE` / `AI-GENERATED IMAGE` / `INCONCLUSIVE` fusion + separate `manipulation_finding` + updated Evidence DNA Graph.
- [frontend/src/types/forensics.ts](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/frontend/src/types/forensics.ts) — added `manipulation_finding`, `score_breakdown`, `ai_*` summary types.
- [frontend/src/components/ShellComponents.tsx](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/frontend/src/components/ShellComponents.tsx) — `VerdictBadge` styles `REAL IMAGE`, `AI-GENERATED IMAGE`, `INCONCLUSIVE` (preserving legacy history badges).
- [frontend/src/pages/ImageScannerPage.tsx](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/frontend/src/pages/ImageScannerPage.tsx) — Primary AI Detection card (`CommFor-384` / `CIFAKE` 32×32) + Separate Manipulation Findings card (`CASIA V2`) + Out-of-Domain `CIFAKE` reference row.
- [frontend/src/pages/CommandCenterPage.tsx](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/frontend/src/pages/CommandCenterPage.tsx) — added Primary AI Detector (`CommFor-384`) KPI card (5-column grid).
- [frontend/src/pages/FusionAndUncertaintyPages.tsx](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/frontend/src/pages/FusionAndUncertaintyPages.tsx) — displays separate `CASIA V2` manipulation check banner.
- [frontend/src/pages/HistoryAndReportsPages.tsx](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/frontend/src/pages/HistoryAndReportsPages.tsx) — separates `Primary AI Score` (`CF384`/`CIFAKE`) and `CASIA Edit Check` columns.
- [backend/tests/test_truepixel.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/backend/tests/test_truepixel.py) & [backend/tests/test_cifake_integration.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/backend/tests/test_cifake_integration.py) — updated assertions for uppercase `REAL IMAGE` / `AI-GENERATED IMAGE` / `INCONCLUSIVE` contract.

---

## 5. Benchmark & Calibration Validation (Zero Test-Set Tuning)

### Read-Only Check on Untouched `AIGIBench` Test (`n = 98`: `49 Real + 49 AI`, 7 Unseen Subsets)
*(Using validation-only Platt params `a = 0.4952, b = 1.8049` fitted strictly on disjoint validation split `seed = 9001077`, `0` SHA-256 overlap)*

| Calibration | Acc | Prec | Recall (TPR) | F1 | ROC-AUC | Brier | CM `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---|
| Raw `sigmoid(z)` @ `0.50` | 0.8265 | 0.9706 | 0.6735 | 0.7952 | 0.9675 | 0.1399 | `[[48, 1], [16, 33]]` |
| Temp (`T = 3.038`) @ `0.50` | 0.8265 | 0.9706 | 0.6735 | 0.7952 | 0.9675 | 0.1154 | `[[48, 1], [16, 33]]` |
| **Val-Platt @ `0.50`** | **0.9286** | **0.9565** | **0.8980** | **0.9263** | **0.9675** | **0.0667** | `[[47, 2], [5, 44]]` |

- **Val-Platt 3-Zone Band (`≤ 0.35` / `0.35–0.65` / `≥ 0.65`) on Untouched Test (`n=98`):**
  - Real correctly labeled `REAL IMAGE`: **`42/49`** | False positives (`AI-GENERATED IMAGE`): **`1/49` (`2.0%`)**
  - AI correctly labeled `AI-GENERATED IMAGE`: **`40/49`** | False negatives (`REAL IMAGE`): **`3/49` (`6.1%`)**
  - Honest `INCONCLUSIVE`: **`12/98` (`12.2%`)**
- **Untouched `CASIA V2` Real Photographs (`n=30`, exact `Resize 440 → CenterCrop 384`):**
  - Raw @ `0.50`: **`0/30` FP** (max `0.1081`)
  - Val-Platt 3-zone: **`26/30` `REAL IMAGE`**, **`3/30` `INCONCLUSIVE`**, **`1/30` (`3.3%`) FP** (`max = 0.6813`).
- **JPEG Robustness (Disjoint Val `n=98`):**
  - `Q85`: `ROC-AUC = 0.9863`, `FPR = 0.0000`, Platt `Acc = 0.8980`, `Rec = 0.7959`, `F1 = 0.8864`
  - `Q65`: `ROC-AUC = 0.9642`, `FPR = 0.0000`, Platt `Acc = 0.8367`, `Rec = 0.6735`, `F1 = 0.8049`

---

## 6. Verification & Live End-to-End Test Results

### Automated Checks
- `frontend`: `npx.cmd tsc --noEmit && npm.cmd run build` → **PASS** (`✓ built in 6.01s`, 0 TypeScript errors)
- `backend/tests/test_truepixel.py` → **PASS** (5/5)
- `backend/tests/test_cifake_integration.py` → **PASS** (4/4)
- `backend/tests/test_commfor_integration.py` → **PASS** (4/4)
- Invalid upload (`POST /api/analyze` with non-image bytes) → **HTTP 400 PASS**
- `/api/analyze/ai-generated` auto-routing (`high-res → CommFor-384`, `32×32 → CIFAKE`) → **PASS**
- PDF export (`POST /api/report/{id}/export?format=pdf`) → **PASS (`1,744,219` bytes)**

### Live `POST /api/analyze` End-to-End Matrix (`failures = 0`)

| Case | Size | Verdict | Primary AI Detector | Val-Platt (`Raw`) | CASIA Edit Check | Result |
|---|---|---|---|---|---|---|
| `A_casia_authentic` | `384×256` | **`REAL IMAGE`** | `commfor_ai_detector` | `0.320` (`0.006`) | `authentic (0.103)` | PASS |
| `A_casia_auth_q65` (JPEG Q65) | `384×256` | **`REAL IMAGE`** | `commfor_ai_detector` | `0.196` (`0.002`) | `authentic (0.132)` | PASS |
| `B_casia_splicing` | `800×521` | **`REAL IMAGE`** | `commfor_ai_detector` | `0.273` (`0.004`) | **`tampered (0.868)`** | PASS |
| `C_casia_copymove` | `800×521` | **`REAL IMAGE`** | `commfor_ai_detector` | `0.165` (`0.001`) | **`tampered (0.812)`** | PASS |
| `D_cifake_real_32` | `32×32` | **`REAL IMAGE`** | `ai_generated_detector` | `0.003` (`0.004`) | `out_of_domain` | PASS |
| `E_cifake_fake_32` | `32×32` | **`AI-GENERATED IMAGE`** | `ai_generated_detector` | `0.998` (`0.998`) | `out_of_domain` | PASS |
| `F_casia_ambiguous` | `637×387` | **`REAL IMAGE`** | `commfor_ai_detector` | `0.149` (`0.001`) | `borderline (0.508)` | PASS |
| `USER_WhatsApp_2.32` | `728×1600` | **`REAL IMAGE`** | `commfor_ai_detector` | `0.025` (`0.000`) | `borderline (0.531)` | PASS |
| `USER_WhatsApp_2.29` | `900×1600` | **`INCONCLUSIVE`** | `commfor_ai_detector` | `0.610` (`0.061`) | `borderline (0.582)` | PASS |
| `USER_test1_png` | `1197×1314` | **`AI-GENERATED IMAGE`** | `commfor_ai_detector` | `0.838` (`0.417`) | `borderline (0.417)` | PASS |
| `USER_dbms_poster` | `1024×1536` | **`INCONCLUSIVE`** | `commfor_ai_detector` | `0.617` (`0.064`) | `borderline (0.627)` | PASS |

*(Temporary E2E rows were cleaned from SQLite after verification; existing user investigations remain preserved.)*

### Failed Tests
- **None** after updating legacy `"Inconclusive"`/`"Likely authentic"` test assertions to the new uppercase `REAL IMAGE` / `AI-GENERATED IMAGE` / `INCONCLUSIVE` contract.

---

## 7. Remaining Honest Limitations

1. **Not a universal AI-generated image detector:** Misses still occur on harder unseen generators (`Imagen3`, in-the-wild `CommunityAI`, heavily compressed `SocialRF`).
2. **Digital artwork / graphic posters & heavy WhatsApp compression:** `USER_dbms_poster` and `USER_WhatsApp_2.29` landed in `0.610–0.617` (`INCONCLUSIVE`), because non-photographic graphics and heavy messaging compression shift ViT statistics — returning `INCONCLUSIVE` is intentionally safer than forcing a false positive.
3. **Center-crop coverage:** `CenterCrop(384)` after `Resize(440)` inspects the central region and omits outer margins on tall/wide aspect ratios (e.g., screenshots).
4. **No browser UI click-through test run in this turn:** Frontend TypeScript compilation, Vite production build, live HMR served file check, and full backend HTTP E2E uploads were verified. Do a quick visual refresh (`Ctrl+Shift+R`) in your browser before the review.
5. **Preservation confirmed:** `trained_models/*`, `candidate_models/commfor-model-384/*`, `commfor_*_results.json`, `truepixel.db`, and `Downloads/imagenet_glide-009.z01` are intact.

---

## 8. Launch Instructions

Backend and frontend are **already running and updated**:
- **Frontend:** `http://127.0.0.1:5173` *(hard-refresh once with `Ctrl+Shift+R`)*
- **Backend:** `http://127.0.0.1:8000`
- **Cold restart (if needed):** `.\start_truepixel.ps1` from `C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL`
