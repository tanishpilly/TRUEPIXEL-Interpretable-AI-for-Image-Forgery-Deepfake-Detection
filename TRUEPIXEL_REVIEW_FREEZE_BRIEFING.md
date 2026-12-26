# TRUEPIXEL — Hackathon Review Freeze Briefing

**Freeze Date:** 2026-12-26  
**Strategy:** **Option A — Freeze Live Verified App & Showcase `CommFor-384` as Validated Research Candidate**  
**Live Endpoints (Verified HTTP 200):**
- Frontend: `http://127.0.0.1:5173`
- Backend: `http://127.0.0.1:8000` (`/api/health` OK, `44` investigations persisted in SQLite)

> **Freeze Confirmed:** Zero edits made to `backend/`, `frontend/`, `trained_models/*`, calibration JSONs, Evidence Fusion logic, decision thresholds, or `Downloads/imagenet_glide-009.z01`. No new dependencies installed. `CommFor-384` remains strictly isolated in `candidate_models/commfor-model-384/`.

---

## 1. Model Comparison: Integrated Production vs. Experimental Candidate

| Property | `CASIA V2 ForgeryDetector` | `CIFAKE AIGeneratedDetector` | `CommFor-384` *(Candidate)* |
|---|---|---|---|
| **Status** | **INTEGRATED (Active Live)** | **INTEGRATED (Active Live)** | **EXPERIMENTAL / ISOLATED (Not Integrated)** |
| **Version / Repo** | `casia2-efficientnet_b0-grouped-v2-20261226` | `cifake-resnet32-v1-20261226` | `OwensLab/commfor-model-384` (CVPR 2025, MIT) |
| **Architecture** | EfficientNet-B0 (`4.01M` params, `224×224`) | CifakeResNet32 (`1.01M` params, `32×32`) | ViT-S/16 (`87.3 MB`, `Resize 440 → Crop 384`) |
| **Task / Responsibility** | **Post-hoc image manipulation** (authentic vs. splicing `Tp_D` / copy-move `Tp_S`) | **Low-res AI-generation detection** (CIFAR-10 real vs. SD v1.4 fake) | **High-res multi-generator AI detection** (research candidate only) |
| **Validated Domain** | Natural photos (source-grouped CASIA 2.0) | Native `32×32` CIFAR-style images (`OUT OF DOMAIN` for high-res) | High-res photos (`min(w, h) ≥ 384 px`; `256–383 px` caution) |
| **Training / Eval Split** | Zero-leakage grouped split (`4,800` bal. train / `1,863` val / `1,863` test; `0` host/donor overlap) | Official CIFAKE (`100k` train / `20,000` official test) | Pretrained on ~`4.8k` HF/manual generators; tested on **independent `AIGIBench`** |
| **Headline Metrics** | Test `n=1,863`: Acc **`0.7150`**, F1 **`0.6849`**, ROC-AUC **`0.7859`** (`Tp_D` rec `0.7300`, `Tp_S` rec `0.8038`) | Official Test `n=20,000`: Acc **`0.9435`**, F1 **`0.9438`**, ROC-AUC **`0.9867`** | Test `n=98`: AUC **`0.9675`**, Prec **`0.9706`**, FPR **`0.0204`**, Rec@0.5 **`0.6735`**; Disjoint Val `n=98`: AUC **`0.9650`** |
| **Calibration (Val-Only)** | Temp scaling **`T = 1.4713`** (test ECE `0.0857 → 0.0674`, Brier `0.1919 → 0.1872`) | Temp scaling **`T = 0.9790`** (test ECE `0.0040`, Brier `0.0420`) | Isolated only: Temp `T = 3.0379`; Platt `a = 0.4952, b = 1.8049` (LOSO ECE `0.1583 → 0.0876`) |
| **Checkpoint** | `trained_models/casia_forgery_grouped_v2.pt` *(V1 rollback preserved)* | `trained_models/cifake_aigen_best.pt` | `candidate_models/commfor-model-384/model.safetensors` |

**Core Design Principle:** None of the three models are interchangeable or averaged together. `CASIA V2` answers *"was this photo edited?"*, `CIFAKE` answers *"is this 32×32 image SD v1.4?"*, and `CommFor-384` is being evaluated to answer *"does this high-res image show multi-generator AI synthesis?"*

---

## 2. `CommFor-384` Independent Evaluation Summary

- **Methodology:** Pure-stdlib **HTTP Range `ZipFile` streaming** directly from the independent **`HorizonTEL/AIGIBench`** test-only benchmark (NeurIPS Datasets & Benchmarks, `cc-by-nc-sa-4.0`) — zero ZIP archives saved to disk. Upstream preprocessing verified verbatim from `JeongsooP/Community-Forensics`: `Resize(440, BILINEAR) → CenterCrop(384) → ToTensor([0,1]) → ImageNet norm → sigmoid(logit)`.
- **Strict Split Separation:**
  - **Test (`n=98`: 49 real + 49 AI, seed `20261226`):** `7+7` each from `FLUX1-dev`, `SD3`, `Midjourney`, `DALLE-3`, `Imagen3`, `CommunityAI`, `SocialRF`. Fixed threshold `0.50` — **zero tuning on test data.**
  - **Disjoint Validation (`n=98`: 49 real + 49 AI, seed `9001077`):** `0` SHA-256 overlap with the `98` test hashes or local files. Used for JPEG robustness (`original` / `Q85` / `Q65`) and validation-only calibration (evaluated with **Leave-One-Subset-Out CV**).
- **Format-Confounding Control:**
  - On PNG-only test images (`22` real PNG + `49` AI PNG): **`0/22` FP (`0.0%` FPR)**, **`ROC-AUC = 0.9852`**.
  - On `JPEG Q85` / `Q65` (all `98` images forced into JPEG): **`ROC-AUC = 0.9863` / `0.9642`**, **`FPR = 0.0000` (`0/49`)**. Rules out a PNG-vs-JPEG shortcut.

### JPEG Robustness & Calibration (Disjoint Validation `n=98`)

| Condition / Calibration | Acc | Recall (TPR) | F1 | ROC-AUC | FPR | ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original — Raw `sigmoid(z)`** | 0.8265 | 0.6939 | 0.8000 | 0.9650 | 0.0408 | 0.1583 | 0.1357 | 0.5727 |
| **Original — LOSO Temp (`z/T`)** | 0.8265 | 0.6939 | 0.8000 | 0.9650 | 0.0408 | 0.1295 | 0.1154 | 0.3633 |
| **Original — LOSO Platt (`a·z+b`)** | **0.9082** | **0.8571** | **0.9032** | 0.9650 | 0.0408 | **0.0876** | **0.0728** | **0.2826** |
| **JPEG Q85 — Raw → Platt(Orig)** | `0.7755 → 0.8980` | `0.5510 → 0.7959` | `0.7105 → 0.8864` | **0.9863** | **0.0000** | `0.2199 → 0.1081` | `0.1848 → 0.0692` | `0.7986 → 0.2234` |
| **JPEG Q65 — Raw → Platt(Orig)** | `0.7245 → 0.8367` | `0.4490 → 0.6735` | `0.6197 → 0.8049` | **0.9642** | **0.0000** | `0.2735 → 0.1345` | `0.2381 → 0.1105` | `1.2267 → 0.3358` |

### Honest Limitations (State Openly to Judges)
- **Not a universal AI detector:** Hard misses remain on `Imagen3` (test `AI recall = 0.429`), in-the-wild `CommunityAI` (val `AUC` drops `0.939 → 0.775` at `Q65`), and social-media-recompressed `SocialRF`.
- **Small benchmark slices:** `n=98` test + `n=98` val (`7+7` per subset) — strong directional signal, wide per-subset confidence intervals.
- **JPEG logit shift:** Compression shifts raw logits negative, depressing uncalibrated `0.50` recall unless properly calibrated.
- **Low-res upscaling sensitivity:** Sole test FP (`DALLE-3/0_real/27992.jpg`, `P=0.9979`) was `256×256` (`0/48` FPs above `256 px` and `0/30` on CASIA real photos).

---

## 3. Why `CommFor-384` Is NOT Yet Integrated (Talking Point for Judges)

> *"We benchmarked a strong CVPR 2025 ViT candidate (`OwensLab/commfor-model-384`, MIT) and achieved `0.9675` ROC-AUC on unseen `AIGIBench` generators (`FLUX1-dev`, `SD3`, `Midjourney`, `DALLE-3`, `Imagen3`, `CommunityAI`, `SocialRF`). We deliberately kept it out of our live Evidence Fusion engine today for three disciplined ML engineering reasons:*
> 1. ***Calibration shift:*** *Its raw sigmoid output is conservatively miscalibrated (`ECE = 0.1678`, `Recall @ 0.50 = 0.6735`), and JPEG re-encoding pushes logits further negative (raw recall drops to `0.4490` at Q65 even though AUC stays `0.9642`).*
> 2. ***False-positive risk from aggressive shifting:*** *Validation-only Platt scaling recovers recall (`0.8571` LOSO) by moving the `0.50` decision boundary down to raw `P(AI) = 0.0255`. That shift must be stress-tested against edited/filtered real-world photographs and paired with a 3-zone borderline band before trusting it in live fusion.*
> 3. ***System stability:*** *With the review imminent, freezing our verified, reproducible `CASIA V2 + CIFAKE` pipeline avoids unverified UI/fusion regressions while giving us a principled, validated V2 roadmap — not a rushed demo hack."*

---

## 4. Verified Live Demo Check (Executed Post-Freeze)

All checks passed read-only / stateless against the live servers:
- `GET http://127.0.0.1:8000/api/health` → **HTTP 200**, `forgery_model_loaded: true`, `ai_generated_model_loaded: true`, `total_investigations: 44`.
- `GET http://127.0.0.1:8000/api/models/status` → **HTTP 200**, active `casia2-efficientnet_b0-grouped-v2-20261226` (`rollback_v1_available: true`) + `cifake-resnet32-v1-20261226`.
- `GET http://127.0.0.1:5173/` → **HTTP 200**.
- Stateless live inference verified verbatim:
  - `A_casia_authentic.jpg` (`/api/analyze/forgery`) → **`authentic`**, cal **`0.1031`** (raw `0.0398`, `T=1.4713`).
  - `B_casia_splicing.png` (`/api/analyze/forgery`) → **`tampered`**, cal **`0.8676`** (raw `0.9408`, `T=1.4713`).
  - `E_cifake_fake.jpg` (`/api/analyze/ai-generated`) → **`ai_generated`**, cal **`0.9983`** (raw `0.9980`, `T=0.9790`).

*(Backup launch command if servers restart: `.\start_truepixel.ps1` from project root.)*

---

## 5. Short Reviewer Demonstration Sequence (3–4 Minutes)

Demo images live in `runtime/demo_samples/` (strictly untouched test splits — see [DEMO_SAMPLE_MANIFEST.md](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/DEMO_SAMPLE_MANIFEST.md)).

1. **`0:00–0:30` — Command Center & Architecture:** Open `http://127.0.0.1:5173`. Explain TRUEPIXEL's philosophy (*"Don't just detect. Investigate. Verify. Explain."*) and show the two independent live models (`CASIA V2` manipulation vs. `CIFAKE` `32×32` AI-gen) + `44` persisted investigations.
2. **`0:30–1:15` — Manipulation Detection (`B_casia_splicing.png`):** Upload in **Image Scanner** → shows **`Likely manipulated`**, `CASIA V2 = 0.8676` (`in_domain`), `CIFAKE = 0.0080` (`OUT OF DOMAIN` due to resolution mismatch). Show **Forensic X-Ray** and explicitly note Grad-CAM is *model attention, NOT pixel-level ground truth*.
3. **`1:15–1:45` — Authentic Control (`A_casia_authentic.jpg`):** Upload → **`Likely authentic`**, `CASIA V2 = 0.1031`. Briefly contrast with **`C_casia_copymove.png`** (`0.8124`, `Likely manipulated`) if time permits.
4. **`1:45–2:15` — Independent AI-Gen Detector (`E_cifake_fake.jpg`):** Upload `32×32` SD v1.4 sample → **`Likely AI-generated`**, `CIFAKE = 0.9983` (`in_domain`), `CASIA V2 = 0.1669` (`authentic` — showing task independence!).
5. **`2:15–2:45` — Honesty & Uncertainty (`F_casia_ambiguous.jpg`):** Upload borderline splice → **`Inconclusive`** (`CASIA V2 = 0.5082`, `borderline_forgery_score` flag). Open **Evidence Fusion**, **Uncertainty Shield**, and **Evidence DNA Graph** to show how contradictions are preserved instead of averaged away.
6. **`2:45–3:15` — Differentiators + Trust Passport & PDF:** Quickly click **Cross-Examination Lab**, **Counterfactual Investigation**, and **Trust Passport / PDF Report** (SHA-256 + model versions + calibration + limitations).
7. **`3:15–3:45` — Research Rigor (`CommFor-384` Slide/Charts):** Show the two preserved plots ([confusion matrix](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/commfor_positive_class_confusion_matrix.png) & [JPEG/calibration plot](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/commfor_val_jpeg_robustness.png)) and explain why we froze live integration pending edited-real-photo FPR checks.

---

## 6. Preserved Reports & Artifacts Inventory

- **CommFor-384 Research & Evaluation:**
  - [TRUEPIXEL_PRETRAINED_VS_CIFAKE_COMPARISON.md](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/TRUEPIXEL_PRETRAINED_VS_CIFAKE_COMPARISON.md)
  - [TRUEPIXEL_COMMFOR_POSITIVE_CLASS_EVALUATION.md](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/TRUEPIXEL_COMMFOR_POSITIVE_CLASS_EVALUATION.md)
  - [TRUEPIXEL_COMMFOR_VALIDATION_AND_JPEG_REPORT.md](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/TRUEPIXEL_COMMFOR_VALIDATION_AND_JPEG_REPORT.md)
  - [commfor_positive_class_results.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/commfor_positive_class_results.json) & [commfor_val_jpeg_results.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/commfor_val_jpeg_results.json)
  - [commfor_val_calibration.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/candidate_models/commfor-model-384/commfor_val_calibration.json) *(isolated)*
  - [commfor_positive_class_confusion_matrix.png](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/commfor_positive_class_confusion_matrix.png), [commfor_positive_class_per_generator.png](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/commfor_positive_class_per_generator.png), [commfor_val_jpeg_robustness.png](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/commfor_val_jpeg_robustness.png)
- **Active Production Models & Backups:**
  - `trained_models/casia_forgery_grouped_v2.pt` (active), `casia_forgery_best.pt` (V1 rollback), `cifake_aigen_best.pt` (active)
  - `trained_models/casia_v2_temperature_calibration.json`, `cifake_temperature_calibration.json`, `temperature_calibration.json`
  - `generalized_aigen_colab.zip` (untouched backup)
