# TRUEPIXEL — CIFAKE Integration Report (`CIFAKE_INTEGRATION_REPORT.md`)

**Status:** Complete & Verified End-to-End  
**Date:** 2026-12-26

---

## 1. Independent Dual-Model Architecture

| Service | Dataset | Architecture | Input | Checkpoint | Model Version | Calib `T` |
| --- | --- | --- | --- | --- | --- | ---: |
| `ForgeryDetector` | CASIA 2.0 (`Au` vs `Tp`) | `ResNet18` (ImageNet pretrained) | `224×224` | `trained_models/casia_forgery_best.pt` | `casia2-resnet18-v1-20261226` | `3.4383` (val-only) |
| `AIGeneratedDetector` | CIFAKE (`REAL` vs `FAKE`) | `CifakeResNet32` (`1,007,650` params) | Native `32×32` | `trained_models/cifake_aigen_best.pt` | `cifake-resnet32-v1-20261226` | `0.9790` (val-only) |

Both checkpoints remain completely separate. The original CASIA checkpoint and prior audit findings (including source-photo leakage across CASIA splits) are preserved untouched.

---

## 2. Dataset & Evaluation Highlights

- **Inspection report:** [`CIFAKE_INSPECTION_REPORT.md`](CIFAKE_INSPECTION_REPORT.md) (`120,000` valid `32×32` RGB JPEGs, `0` corrupt, CRC-32 passed, `0` unsafe paths).
  - Official-dataset leakage audited honestly: `378` exact MD5 overlaps across official `train ∩ test`, `386` exact 64-bit `dHash` matches, `~5.2%` near-duplicates (`Hamming ≤ 4`).
- **Evaluation report:** [`CIFAKE_MODEL_EVALUATION.md`](CIFAKE_MODEL_EVALUATION.md) (evaluated on **all 20,000** official held-out test images):
  - **Accuracy:** `94.35%` | **F1 (`ai_generated`):** `0.9438` | **ROC-AUC:** `0.9867`
  - **Confusion Matrix:** `[[9,394, 606], [523, 9,477]]`
  - **Calibration:** Raw ECE `0.0040`, Brier `0.0420` (val-only `T = 0.9790` → ECE `0.0041`, NLL `0.1460`)
- **Plots:** [`cifake_confusion_matrix.png`](cifake_confusion_matrix.png), [`cifake_training_curves.png`](cifake_training_curves.png), [`cifake_reliability_diagram.png`](cifake_reliability_diagram.png).

---

## 3. Integration Updates Completed

- **Backend:**
  - `backend/models/cifake_arch.py` — Native 32×32 residual CNN (no blind 224×224 upscaling).
  - `backend/models/ai_generated_detector.py` — Independent checkpoint loader, val-only temperature scaling, explicit downscale warning for high-res uploads (`>64 px`), honest `unavailable` state when checkpoint missing.
  - `backend/forensic/evidence_fusion.py` — Treats CASIA (manipulation) and CIFAKE (32×32 AI-gen) as distinct tasks; adds `cifake_resolution_mismatch` uncertainty flag; returns `Inconclusive` rather than blindly merging conflicting high-res scores.
  - `backend/main.py` — `/api/datasets/status` exposes `cifake_inspection` + `cifake_metrics`; `/api/models/status`, `/api/analyze`, `/api/analyze/ai-generated`, and `/api/analyze/forgery` operate independently.
  - `backend/services/report_pdf.py` — Displays both detectors separately with task labels, raw & calibrated scores, model versions, and non-merging caveat.
- **Frontend:**
  - `CommandCenterPage.tsx` — Displays live CIFAKE F1/AUC/test count KPI and `archive (6).zip` verified status alongside CASIA 2.0 and incomplete GenImage `.z01`.
  - `ImageScannerPage.tsx` — Renders two clearly separated cards (**Manipulation Detection — CASIA 2.0** and **AI-Generated Image Detection — CIFAKE 32×32**) with calibrated/raw scores, model versions, and domain limitations.
  - Frontend production build verified clean (`tsc && vite build`, `5.83s`).

---

## 4. Documented Limitations

- **CASIA 2.0:** Preliminary metrics (`67.4%` acc, `0.749` AUC) still reflect source-photo split leakage documented in `reports/audit/MODEL_RELIABILITY_AUDIT.md` until grouped-split retraining is performed.
- **CIFAKE:** Trained strictly on `32×32` CIFAR-10 real vs Stable Diffusion v1.4 synthetic imagery. Does NOT generalize to modern high-resolution generators (Midjourney, Flux, DALL-E 3, Imagen, Sora).
- **GenImage:** Incomplete `.z01` archive remains preserved untouched.
