# TRUEPIXEL — Pretrained Generalized AI Detector vs. CIFAKE Comparison Report

**Date:** 2026-12-26  
**Workspace:** `C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL`  
**Machine-readable results:** [pretrained_vs_cifake_eval.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/pretrained_vs_cifake_eval.json)  
**Evaluation script:** [eval_pretrained_vs_cifake.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/scripts/eval_pretrained_vs_cifake.py)  
**Status:** Isolated candidate evaluation ONLY — **no live TRUEPIXEL checkpoints, Evidence Fusion rules, thresholds, or frontend/backend files were modified.**

---

## Executive Summary

We researched six public Hugging Face AI-generated image detectors and selected **`OwensLab/commfor-model-384`** (CVPR 2025 *Community Forensics*, **MIT license**, **87.3 MB**, ViT-S/16 @ `384×384`). Running a standalone head-to-head comparison against TRUEPIXEL's existing **`CIFAKE CifakeResNet32`** (`cifake-resnet32-v1-20261226`) demonstrates **strong, complementary domain separation**:

- **Low-resolution `32×32` CIFAR/SD1.4 domain (`n=60`):** `CIFAKE` dominates (**95.0% accuracy, 0.9867 ROC-AUC, 4.6 ms/img CPU**). `CommFor-384` degrades severely when forced to upscale `32×32` images by 12× (`58.3%` accuracy, `0.6244` ROC-AUC).
- **High-resolution real photographs (`n=30`, untouched CASIA V2 grouped test `Au`):** `CommFor-384` achieves **0.0% false-positive rate (0/30, mean `P(AI) = 0.0118`)** at `~110 ms/img` CPU, whereas `CIFAKE` produces **23.3% false positives (7/30, mean `P(AI) = 0.3073`)**.
- **Unlabeled user uploads & edited CASIA images:** `CommFor-384` avoids false alarms on WhatsApp JPEGs (`0.000`, `0.002`), the DBMS poster (`0.003`), and edited real photos (`0.0005`–`0.0019`), while flagging `USER_test1.png` (`1197×1314`) at `P(AI) = 0.7543` (`CIFAKE` gave `0.0642`). *(Note: `USER_test1.png` is unlabeled, so this is qualitative observation only, not a scored accuracy claim.)*

**Critical Honest Gap:** The local machine currently has **no labeled high-resolution AI-generated test set** (e.g., FLUX.1, SD3, Midjourney, DALL-E 3). Therefore, **`CommFor-384`'s recall/TPR and ROC-AUC on modern high-resolution AI generators have NOT yet been independently measured locally.** Do not integrate it into Evidence Fusion or claim modern generator recall until that positive-class check is completed.

**Colab Training Fallback:** **Not required right now.** Because `OwensLab/commfor-model-384` is MIT-licensed, peer-reviewed, compact (`87.3 MB`), fast on CPU (`~110 ms/img`), and achieved `0/30` FPR on real photos, training a custom detector on Colab/Kaggle is unnecessary unless the upcoming high-resolution AI-image recall test disappoints. The existing [generalized_aigen_colab.zip](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/generalized_aigen_colab.zip) (`25,475` bytes) is preserved untouched as a fallback.

---

## Phase 1 — Pretrained Model Research

Metadata was inspected via [check_pretrained_detectors.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/scripts/check_pretrained_detectors.py) before downloading any weights.

| Repository | License | Gated | Weights Size | Architecture / Scope | Selection Verdict |
|---|---|---:|---:|---|---|
| **`OwensLab/commfor-model-384`** | **MIT** | No | **87.3 MB** | ViT-S/16 @ `384×384` (*Community Forensics*, CVPR 2025). Trained on thousands of generators (GANs + diffusion, incl. paper corpus). | **Selected candidate** — clear MIT license, peer-reviewed unseen-generator eval, tiny safetensors checkpoint, high-res native input. |
| `OwensLab/commfor-model-224` | MIT | No | 86.7 MB | ViT-S/16 @ `224×224` (same paper family) | Superseded by `-384` variant (higher spatial detail preservation & higher community adoption). |
| `Organika/sdxl-detector` | CC-BY-NC-3.0 | No | 1,389.3 MB | Swin fine-tuned on Wikimedia vs. SDXL only | Rejected — single-generator (SDXL) training scope, non-commercial license, bloated checkpoint repo. |
| `umm-maybe/AI-image-detector` | CC-BY-4.0 | No | 347.6 MB | ViT (2022 artistic/VQGAN+CLIP era) | Rejected — outdated generator coverage. |
| `dima806/ai_vs_real_image_detection` | Apache-2.0 | No | 4,805.8 MB | Repo includes full training checkpoints | Rejected — excessive download size (~4.8 GB) and less rigorous unseen-generator methodology than CVPR 2025 paper. |
| `Ateeqq/ai-vs-human-image-detector` | Apache-2.0 | No | 371.6 MB | Unspecified multi-generator evaluation rigor | Rejected in favor of peer-reviewed `OwensLab/commfor-model-384`. |

### Isolated Candidate Files Downloaded
- [config.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/candidate_models/commfor-model-384/config.json) (`116` bytes):
  `{"device": "cuda", "freeze_backbone": false, "input_size": 384, "model_size": "small", "patch_size": 16}`
- [model.safetensors](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/candidate_models/commfor-model-384/model.safetensors) (`87,262,324` bytes)

### Architecture & Preprocessing Verification
- Architecture replicated verbatim from `OwensLab/Community-Forensics` (`models.py`):
  `timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False)` with `vit.head = nn.Linear(384, 1, bias=True)`.
- Loaded with `strict=True` (zero missing/unexpected keys).
- Score interpretation: trained with `BCEWithLogitsLoss`; `P(AI) = torch.sigmoid(logit)`.
- **Preprocessing note:** [eval_pretrained_vs_cifake.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/scripts/eval_pretrained_vs_cifake.py) applies `Resize(384, BICUBIC)` (short-edge) → `CenterCrop(384)` → `ToTensor()` → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Because the helper `determine_resize_crop_sizes(args)` in the upstream repo was not inspected verbatim, exact upstream crop-ratio parity should be double-checked before any future production integration. Note also that `CenterCrop(384)` drops peripheral content on very tall/wide aspect ratios (e.g., `728×1600` WhatsApp screenshots).

---

## Phase 2 — Local Head-to-Head Evaluation Results

### A. Quantitative Suite A — Official CIFAKE Test Subset (`32×32`, `n = 60`: 30 REAL / 30 FAKE)

| Metric | `CIFAKE ResNet32` (In-Domain) | `CommFor-384` (12× Upscaled OOD) |
|---|---:|---:|
| Accuracy | **0.9500** | 0.5833 |
| Precision | **0.9355** | 0.6316 |
| Recall | **0.9667** | 0.4000 |
| F1 | **0.9508** | 0.4898 |
| ROC-AUC | **0.9867** | 0.6244 |
| ECE (10-bin) | **0.0321** | 0.3592 |
| Brier Score | **0.0462** | 0.3538 |
| Avg CPU Inference | **4.6 ms/img** | 115.1 ms/img |

*Interpretation:* `CIFAKE` remains the right tool for native `32×32` CIFAR-style imagery. `CommFor-384` must **not** be run on `32×32` inputs upscaled to `384×384` (extreme interpolation artifacts cause both poor accuracy and severe miscalibration).

### B. Quantitative Suite B — Untouched CASIA V2 Grouped Test Authentic Photos (`n = 30`, Real-Only FPR Test)

| Metric | `CIFAKE ResNet32` (OOD High-Res) | `CommFor-384` (In-Domain High-Res) |
|---|---:|---:|
| **False-Positive Rate @ 0.5** | **0.2333** (7 / 30 flagged as AI) | **0.0000** (0 / 30 flagged as AI) |
| Mean `P(AI)` on Real Photos | 0.3073 | **0.0118** |
| Avg CPU Inference | 5.7 ms/img | 110.1 ms/img |

*Interpretation:* On genuine camera photographs from an untouched, leak-free split, `CommFor-384` dramatically outperforms `CIFAKE` in specificity / false-alarm rate (`0.0%` vs `23.3%`). **Caveat:** Because Suite B contains only real photographs (`y = 0`), precision, recall, F1, and ROC-AUC cannot be computed on Suite B.

### C. Qualitative Side-by-Side Comparison — Demo Samples & Real User Uploads

| Image | Size | Ground Truth (AI?) | `CIFAKE P(AI)` | `CIFAKE ms` | `CommFor-384 P(AI)` | `CommFor-384 ms` |
|---|---|---|---:|---:|---:|---:|
| `A_casia_auth` | 384×256 | Real photo (`0`) | 0.0407 | 9.0 | **0.0171** | 124.9 |
| `B_casia_splice` | 800×521 | Edited real (`0`) | 0.0080 | 5.9 | **0.0019** | 119.9 |
| `C_casia_copymove` | 800×521 | Edited real (`0`) | 0.0062 | 4.9 | **0.0009** | 111.3 |
| `D_cifake_real` | 32×32 | Real CIFAR-10 (`0`) | **0.0032** | 4.1 | 0.8068 *(OOD)* | 113.9 |
| `E_cifake_fake` | 32×32 | SD v1.4 AI (`1`) | **0.9983** | 3.8 | 0.4284 *(OOD)* | 102.3 |
| `F_casia_ambig` | 637×387 | Edited real (`0`) | 0.6741 *(FP)* | 5.6 | **0.0005** | 113.1 |
| `USER_WhatsApp_2.32` | 728×1600 | User unlabeled | 0.2778 | 9.4 | **0.0000** | 114.1 |
| `USER_WhatsApp_2.29` | 900×1600 | User unlabeled | 0.7361 | 11.1 | **0.0016** | 116.6 |
| `USER_test1.png` | 1197×1314 | User unlabeled | 0.0642 | 11.5 | **0.7543** | 133.8 |
| `USER_dbms_poster` | 1024×1536 | User unlabeled | 0.0075 | 11.6 | **0.0027** | 135.7 |

*Observations:*
- `CommFor-384` outputs near-zero AI probability on every confirmed real/edited photograph (`0.0005`–`0.0171`), cleanly separating real edited images (`F_casia_ambig`) from AI generation.
- `CommFor-384` and `CIFAKE` sharply disagree on `USER_WhatsApp_2.29` (`0.0016` vs `0.7361`) and `USER_test1.png` (`0.7543` vs `0.0642`). Because those user files have no verified ground-truth labels in this benchmark, those disagreements must be treated as motivating evidence for a labeled high-res test—not proof of correctness on either image.

---

## Known Limitations & What Is NOT Yet Proven

1. **No local high-resolution AI-generated positive class yet:** We have **not** yet measured `CommFor-384` recall/TPR, F1, ROC-AUC, or ECE on labeled high-resolution unseen-generator images (e.g., FLUX.1, SD3, Midjourney v6, DALL-E 3, Imagen, Firefly). A model that always outputs low probabilities would also get `0%` FPR—though `USER_test1.png = 0.7543` and `D_cifake_real = 0.8068` show it is not constant-zero, quantitative recall is still mandatory before integration.
2. **Known-generator vs. unseen-generator split pending:** Only `CIFAKE` (`32×32`, SD v1.4) had both real and AI labels locally. High-res unseen-generator evaluation remains to be executed.
3. **Center-crop limitation:** `CenterCrop(384)` ignores top/bottom or left/right margins on portrait/landscape images (e.g., `728×1600` screenshots). A later optional improvement would be multi-crop averaging, only if needed after the baseline check.
4. **Calibration unverified on high-res:** `CommFor-384` raw `sigmoid(logit)` was evaluated without temperature scaling; its high-res ECE/Brier must be measured on a balanced labeled set before trusting its numeric probability in Evidence Fusion.
5. **Small sample sizes:** Suite A (`n=60`) and Suite B (`n=30`) were intentionally kept tiny for fast CPU verification; final benchmarking should use `n ≥ 100–200` balanced high-res images if feasible.

---

## Phase 3 — Easy Cloud Training Fallback Status

Because `OwensLab/commfor-model-384` provides an open, MIT-licensed, CVPR 2025 pretrained high-resolution detector with zero training cost and `~110 ms/img` CPU inference, **rebuilding/running a Colab training pipeline is NOT recommended right now.**

The existing isolated Colab package remains preserved untouched as a fallback if the high-res recall test reveals unacceptable weakness:
- [generalized_aigen_colab.zip](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/generalized_aigen_colab.zip) (`25,475` bytes)

---

## Phase 4 — Preservation Confirmation

Verified untouched by filesystem timestamps:
- `trained_models/casia_forgery_best.pt` (`44,786,827` B — 11:42:19 AM)
- `trained_models/casia_forgery_grouped_v2.pt` (`16,324,989` B — 1:26:57 PM)
- `trained_models/casia_v2_temperature_calibration.json` (`470` B — 1:26:57 PM)
- `trained_models/cifake_aigen_best.pt` (`4,077,291` B — 12:24:11 PM)
- `trained_models/cifake_temperature_calibration.json` (`434` B — 12:24:11 PM)
- `trained_models/temperature_calibration.json` (`629` B — 11:55:53 AM)
- No modifications to `backend/`, `frontend/`, `Evidence Fusion`, thresholds, or `Downloads/imagenet_glide-009.z01`.
- Total new disk usage: `~87.3 MB` (`candidate_models/commfor-model-384/`).

---

## Recommended Next Step (Simplest, Scientifically Defensible)

1. **Run one small streamed positive-class test (zero bulk download, ~1–2 minutes):**
   Evaluate `OwensLab/commfor-model-384` (and `CIFAKE` for comparison) on **~50–100 balanced high-resolution unseen-generator images** streamed in-memory (`streaming=True`, no large dataset saved to `C:\`) from `OwensLab/CommunityForensics-Eval` or `Lunahera/genimagepp` (e.g., FLUX / SD3 / Midjourney if accessible) + matching real images, plus double-check the exact upstream `determine_resize_crop_sizes` function from `Community-Forensics`.
   Measure: **Accuracy, Precision, Recall/TPR, F1, ROC-AUC, ECE, Brier, per-generator recall, and robustness to JPEG compression.**
2. **If `CommFor-384` passes (strong AUC & recall on unseen high-res generators):**
   Integrate it (with your approval) as an **independent Detector 3 (`highres_aigen_detector`)** with strict resolution routing:
   - `max(w, h) ≤ 64 px` → `CIFAKE ResNet32` in-domain (`CommFor-384` marked `OUT OF DOMAIN`)
   - `min(w, h) ≥ 224 px` → `CommFor-384` in-domain (`CIFAKE` marked `OUT OF DOMAIN`)
   - `64 < ... < 224 px` → flagged as ambiguous/low-resolution domain
   - `CASIA V2 EfficientNet-B0` stays strictly separate for splicing/copy-move manipulation detection.
3. **Only if `CommFor-384` fails the high-res recall test:** Fall back to repairing/running `generalized_aigen_colab.zip` on Colab/Kaggle GPU.
