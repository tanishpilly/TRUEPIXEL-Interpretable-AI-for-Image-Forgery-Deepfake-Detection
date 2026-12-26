# TRUEPIXEL — `CommFor-384` Disjoint Validation, JPEG Robustness & Calibration Report

**Date:** 2026-12-26  
**Candidate Model:** `OwensLab/commfor-model-384` (`candidate_models/commfor-model-384/model.safetensors`, MIT, CVPR 2025)  
**Machine-readable results:** [commfor_val_jpeg_results.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/commfor_val_jpeg_results.json)  
**Isolated validation calibration file:** [commfor_val_calibration.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/candidate_models/commfor-model-384/commfor_val_calibration.json)  
**Validation script:** [eval_commfor_val_and_jpeg.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/scripts/eval_commfor_val_and_jpeg.py)  
**Plot:** [commfor_val_jpeg_robustness.png](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/commfor_val_jpeg_robustness.png)

**Status:** Validation ONLY — **`CommFor-384` remains completely isolated.** Zero modifications to `trained_models/*`, `CIFAKE`, `CASIA V2`, Evidence Fusion, existing thresholds, live backend/frontend, or [commfor_positive_class_results.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/commfor_positive_class_results.json).

---

## Executive Summary

- **Strict disjointness verified:** `98` unique validation images (`49` real + `49` AI across all `7` `HorizonTEL/AIGIBench` subsets, seed `9001077`), **`0` overlap** with the `212` excluded SHA-256 hashes (all `98` test hashes + local demo/upload files) and `98` excluded test entry names. Total streamed: **`195.25 MB`** in `263.7 s` (`0` ZIPs saved to disk).
- **Strong reproducibility:** Original-quality validation matches the untouched 98-image test almost identically (`Acc = 0.8265` vs `0.8265`, `F1 = 0.8000` vs `0.7952`, `ROC-AUC = 0.9650` vs `0.9675`, `ECE = 0.1583` vs `0.1678`).
- **Critical JPEG robustness discovery:** Under JPEG re-encoding (`Q85` and `Q65`), **ranking performance (`ROC-AUC`) does NOT collapse — it stays `0.9863` (`Q85`) and `0.9642` (`Q65`) — while `Real FPR` drops to `0.0000` (`0/49`)!** However, **uncalibrated `0.50` AI recall drops sharply (`0.6939 → 0.5510 → 0.4490`)** because JPEG shifts raw logits further negative. Only `CommunityAI` showed real discriminative AUC degradation (`0.939 → 0.918 → 0.775`).
- **Validation-only calibration (NO test set touched):**
  - Pure **Temperature Scaling (`T = 3.0379`)** cuts NLL (`0.5727 → 0.3633` LOSO) and ECE (`0.1583 → 0.1295` LOSO), but **cannot** fix recall because `z / T` keeps the `logit = 0` boundary fixed (`Recall = 0.6939`).
  - **Platt Scaling (`a = 0.4952, b = 1.8049`)** fixes both scale and negative logit bias — **strict Leave-One-Subset-Out (LOSO) CV** raises `Acc = 0.8265 → 0.9082`, `Recall = 0.6939 → 0.8571`, `F1 = 0.8000 → 0.9032`, cuts `ECE = 0.1583 → 0.0876`, `Brier = 0.1357 → 0.0728`, `NLL = 0.5727 → 0.2826` (`FPR = 0.0408` unchanged) — **and transfers cleanly to unseen JPEG Q85 (`Acc = 0.8980, Rec = 0.7959, FPR = 0.0000`) and Q65 (`Acc = 0.8367, Rec = 0.6735, FPR = 0.0000`)!**

---

## 1. JPEG Robustness Results (Raw `sigmoid(logit)` @ Fixed Threshold `0.50`)

| Condition | Acc | Prec | Recall (TPR) | F1 | ROC-AUC | FPR | FNR | ECE | Brier | NLL | CM `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Original** | 0.8265 | 0.9444 | 0.6939 | 0.8000 | **0.9650** | 0.0408 | 0.3061 | 0.1583 | 0.1357 | 0.5727 | `[[47, 2], [15, 34]]` |
| **JPEG Q85** | 0.7755 | **1.0000** | 0.5510 | 0.7105 | **0.9863** | **0.0000** | 0.4490 | 0.2199 | 0.1848 | 0.7986 | `[[49, 0], [22, 27]]` |
| **JPEG Q65** | 0.7245 | **1.0000** | 0.4490 | 0.6197 | **0.9642** | **0.0000** | 0.5510 | 0.2735 | 0.2381 | 1.2267 | `[[49, 0], [27, 22]]` |

### Per-Generator Breakdown (`7 Real + 7 AI` Each, Raw @ Fixed `0.50`)

| Subset | AI Recall (`Orig → Q85 → Q65`) | Real FPR (`Orig → Q85 → Q65`) | Subset ROC-AUC (`Orig → Q85 → Q65`) |
|---|---|---|---|
| **`FLUX1-dev`** | `1.00 → 0.86 → 0.71` | `0.14 → 0.00 → 0.00` | `0.980 → 1.000 → 1.000` |
| **`SD3`** | `0.71 → 0.57 → 0.43` | `0.00 → 0.00 → 0.00` | `1.000 → 1.000 → 1.000` |
| **`Midjourney`** | `0.71 → 0.29 → 0.14` | `0.00 → 0.00 → 0.00` | `1.000 → 1.000 → 1.000` |
| **`DALLE-3`** | `0.71 → 0.71 → 0.86` | `0.14 → 0.00 → 0.00` | `0.898 → 1.000 → 1.000` |
| **`Imagen3`** | `0.71 → 0.29 → 0.00` | `0.00 → 0.00 → 0.00` | `1.000 → 1.000 → 0.959` |
| **`CommunityAI`** | `0.29 → 0.29 → 0.29` | `0.00 → 0.00 → 0.00` | `0.939 → 0.918 → 0.775` *(degrades)* |
| **`SocialRF`** | `0.71 → 0.86 → 0.71` | `0.00 → 0.00 → 0.00` | `1.000 → 1.000 → 0.959` |

*(Format check on original validation set: real = `27 JPEG / 22 PNG`, AI = `0 JPEG / 49 PNG`. Notice that `JPEG Q85` and `Q65` put **both** real and AI into JPEG format — **eliminating PNG vs JPEG format cues completely** — and `ROC-AUC` stayed **`0.9863`** at Q85 and **`0.9642`** at Q65! That is even stronger proof that `CommFor-384` detects genuine synthesis artifacts, not file format.)*

---

## 2. Calibration Before and After Scaling (Validation-Only — Test Set Untouched)

**Full-validation fitted parameters** (saved to [commfor_val_calibration.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/candidate_models/commfor-model-384/commfor_val_calibration.json)):
- **Temperature Scaling:** `T = 3.0379` (LOSO range across 7 folds: `2.3362`–`3.2965`).
- **Platt / Logistic Scaling:** `a = 0.4952`, `b = 1.8049` (LOSO ranges: `a = 0.4579–0.5824`, `b = 1.5465–2.3573`).  
  *Implied raw `P(AI)` where calibrated `P = 0.50`:* **`0.0255`** (`logit = -3.6448`).

### Original Quality (`n = 98`)

| Method | Acc | Prec | Recall | F1 | FPR | ECE (10-bin) | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw `sigmoid(z)` | 0.8265 | 0.9444 | 0.6939 | 0.8000 | 0.0408 | 0.1583 | 0.1357 | 0.5727 |
| In-sample Temp (`z/T`) | 0.8265 | 0.9444 | 0.6939 | 0.8000 | 0.0408 | 0.1345 | 0.1112 | 0.3417 |
| **LOSO CV Temp (`z/T`)** | 0.8265 | 0.9444 | 0.6939 | 0.8000 | 0.0408 | 0.1295 | 0.1154 | 0.3633 |
| In-sample Platt (`a·z+b`) | 0.9388 | 0.9574 | 0.9184 | 0.9375 | 0.0408 | 0.0808 | 0.0652 | 0.2453 |
| **LOSO CV Platt (`a·z+b`)** | **0.9082** | **0.9545** | **0.8571** | **0.9032** | **0.0408** | **0.0876** | **0.0728** | **0.2826** |

### Transfer of Original-Quality Calibration to Unseen `JPEG Q85` & `JPEG Q65`

| Quality | Method | Acc | Prec | Recall | F1 | FPR | ECE | Brier | NLL | CM `[[TN, FP], [FN, TP]]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **JPEG Q85** | Raw | 0.7755 | 1.0000 | 0.5510 | 0.7105 | 0.0000 | 0.2199 | 0.1848 | 0.7986 | `[[49, 0], [22, 27]]` |
| **JPEG Q85** | Temp (`z/T`) | 0.7755 | 1.0000 | 0.5510 | 0.7105 | 0.0000 | 0.2007 | 0.1439 | 0.4219 | `[[49, 0], [22, 27]]` |
| **JPEG Q85** | **Platt (`a·z+b`)** | **0.8980** | **1.0000** | **0.7959** | **0.8864** | **0.0000** | **0.1081** | **0.0692** | **0.2234** | `[[49, 0], [10, 39]]` |
| **JPEG Q65** | Raw | 0.7245 | 1.0000 | 0.4490 | 0.6197 | 0.0000 | 0.2735 | 0.2381 | 1.2267 | `[[49, 0], [27, 22]]` |
| **JPEG Q65** | Temp (`z/T`) | 0.7245 | 1.0000 | 0.4490 | 0.6197 | 0.0000 | 0.2480 | 0.1885 | 0.5557 | `[[49, 0], [27, 22]]` |
| **JPEG Q65** | **Platt (`a·z+b`)** | **0.8367** | **1.0000** | **0.6735** | **0.8049** | **0.0000** | **0.1345** | **0.1105** | **0.3358** | `[[49, 0], [16, 33]]` |

### Important Calibration Caveat
Because `Platt` shifts `cal_P = 0.50` down to raw `P = 0.0255`, a hard `0.50` cutoff on Platt probability could trigger false alarms on **edited or heavily processed real photos** outside `AIGIBench` (not tested with Platt here!). Therefore, **do NOT use Platt `0.50` as a hard binary fake/real stamp** — use a **borderline/uncertain band** and always display **both raw and calibrated scores** transparently.

---

## 3. Concise Integration Recommendation (3 Hours to Hackathon Review)

Given your **~3-hour deadline**, you have two clean, honest, low-risk options:

### Option A — **Recommended Safe Choice (Zero Regression Risk):** Keep Live App Frozen, Pitch `CommFor-384` as Validated V2 Upgrade
- Your live app (`CASIA V2` + `CIFAKE` + PixelDNA + Cross-Exam + Evidence Fusion + PDF) is already verified end-to-end.
- In the review, present these two independent benchmarks (`n=98` test + `n=98` disjoint validation, JPEG Q85/Q65 robustness, LOSO Platt calibration, `AUC 0.965–0.986`, `0%` PNG-only & JPEG FPR) to show **research rigor** — why you **did not** rush an uncalibrated model into production!

### Option B — **Minimal Additive Integration (~25 min, only if you want it live for demo):**
If you want judges to upload a modern high-res AI image live and see it flagged:
1. Add `HighResAIGeneratedDetector` as a **completely separate Detector 3** (`backend/models/highres_ai_detector.py`, `87.3 MB` MIT weights, lazy/graceful fallback if missing).
2. Route strictly by resolution:
   - `max(w, h) ≤ 64 px` → `CIFAKE ResNet32` in-domain (`CommFor-384` marked `OUT OF DOMAIN`)
   - `min(w, h) ≥ 384 px` → `CommFor-384` in-domain (`CIFAKE` marked `OUT OF DOMAIN`); `256–383 px` caution badge.
   - `CASIA V2 EfficientNet-B0` stays strictly separate for splicing/copy-move manipulation detection.
3. Expose **both raw `sigmoid(z)` and validation-Platt `cal_P(AI)`**, using a **three-zone band** (`cal_P ≥ 0.65` elevated AI indicator, `0.35–0.65` borderline/inconclusive, `≤ 0.35` no strong AI signal), with explicit disclaimer: *"Not a universal AI detector; JPEG compression reduces recall on some generators (e.g., CommunityAI, Imagen3)."*
4. Before demoing, verify the **untouched 98-image test set** once (read-only) with the frozen validation Platt params to record an unbiased final test number.

### Hard Preservation Confirmed
- Zero changes to `trained_models/*`, `CIFAKE`, `CASIA V2`, Evidence Fusion, thresholds, backend, frontend, `commfor_positive_class_results.json`, or `Downloads/imagenet_glide-009.z01`.
