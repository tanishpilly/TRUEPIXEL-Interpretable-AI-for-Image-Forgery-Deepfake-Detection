# TRUEPIXEL — `CommFor-384` Positive-Class Generalization Evaluation

**Date:** 2026-12-26  
**Candidate Model:** `OwensLab/commfor-model-384` (`candidate_models/commfor-model-384/model.safetensors`, MIT, CVPR 2025)  
**Machine-readable results:** [commfor_positive_class_results.json](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/commfor_positive_class_results.json)  
**Evaluation script:** [eval_commfor_positive_class.py](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/scripts/eval_commfor_positive_class.py)  
**Plots:**
- [commfor_positive_class_confusion_matrix.png](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/commfor_positive_class_confusion_matrix.png)
- [commfor_positive_class_per_generator.png](file:///C:/Users/Tanish%20Chandra%20Pilly/.gemini/antigravity/scratch/TRUEPIXEL/reports/commfor_positive_class_per_generator.png)

**Status:** Evaluation ONLY — **candidate remains isolated; no live TRUEPIXEL checkpoints, Evidence Fusion rules, thresholds, backend, or frontend files were modified.**

---

## Executive Summary

On a **completely independent, strictly balanced 98-image cross-benchmark test set** (`49` real + `49` AI-generated across **7 unseen modern subsets** of **`HorizonTEL/AIGIBench`**, NeurIPS Datasets & Benchmarks), **`OwensLab/commfor-model-384`** achieves strong high-resolution generalization **at the fixed default threshold `0.50` (zero test-set tuning)**:

- **ROC-AUC:** **`0.9675`** (vs. `0.6256` for out-of-domain `CIFAKE ResNet32`)
- **Precision:** **`0.9706`** (`33` TP / `1` FP)
- **Recall / TPR @ 0.50:** **`0.6735`** (`33/49` detected, `16` FN)
- **F1 @ 0.50:** **`0.7952`** (vs. `0.4000` for OOD `CIFAKE`)
- **Accuracy @ 0.50:** **`0.8265`** (`81/98`)
- **False-Positive Rate @ 0.50:** **`0.0204`** (`1/49` — a single `256×256` real JPEG)
- **False-Negative Rate @ 0.50:** **`0.3265`** (`16/49` — mix of borderline underconfident scores and hard misses on `Imagen3` / `CommunityAI` / `SocialRF`)
- **Brier / ECE (10-bin):** **`0.1399` / `0.1678`**
- **CPU Inference Latency:** median **`144.7 ms/img`** (mean `246.4 ms/img`)

**Key Scientific Insight (Why `AUC = 0.9675` >> `Recall = 0.6735`):**  
The model ranks real vs. AI photographs remarkably well across all 7 unseen subsets (`AUC` ranges **`0.918`–`1.000`**; `1.000` on `FLUX1-dev`, `SD3`, and `Midjourney`), **but its raw sigmoid probabilities are conservatively shifted low** (`95%` of real images score `< 0.0224`, while several AI images land in `0.15`–`0.43`). This mirrors the upstream CVPR 2025 paper (`mAP = 0.987` vs. `mAcc = 0.893` at `0.50`). **No threshold tuning was performed on this test set** — any calibration/threshold work must happen on a separate validation set before integration.

**Verdict:** `CommFor-384` is **scientifically strong enough to recommend proceeding to controlled calibration & integration planning** as an independent high-resolution AI-generated detector (**NOT** a universal AI detector, and **NOT** replacing `CIFAKE` for `≤64 px` or `CASIA V2` for manipulation detection). Awaiting user approval before making any live changes.

---

## 1. Dataset Selection & Streaming Method

- **Benchmark:** `HorizonTEL/AIGIBench` (*Is Artificial Intelligence Generated Image Detection a Solved Problem?*, NeurIPS Datasets & Benchmarks, `cc-by-nc-sa-4.0`, strictly test-only evaluation).
- **Why AIGIBench instead of `CommunityForensics-Eval`:**
  1. `datasets-server.huggingface.co` returned **HTTP 429 Too Many Requests** on row-level fetches, and Windows Application Control blocked `pyarrow._parquet` / `pyarrow._dataset` native DLLs.
  2. `HorizonTEL/AIGIBench` is an **even stronger cross-benchmark generalization test** (independent research team, independent prompts/real-photo curation, zero overlap with `OwensLab/CommunityForensics` training set of `4,763` HF SD/SDXL models or `manual_set_metadata.csv`).
  3. **Pure-stdlib HTTP Range `ZipFile` streaming** (`Accept-Ranges: bytes`) read only the ZIP central directories and the exact `98` sampled images directly into memory — **`176.10 MB` streamed out of `~76.68 GB` of remote ZIPs (`0.23%`)**, **zero ZIP archives downloaded to disk**.
- **Deduplication & Hygiene:**
  - Deterministic seed: `20261226` (distinct seed offset per subset).
  - Exact SHA-256 deduplication: **`98` unique hashes**, **`0` duplicates**, **`0` overlap** with `runtime/demo_samples/` or `runtime/uploads/`.
  - All `98` images decoded cleanly in native `RGB` (`JPEG` / `PNG`), resolutions `256–3264 px` wide × `256–2448 px` tall.

### Subset Coverage (7 Unseen Modern Subsets, `7 Real + 7 AI` Each)

| Subset | Category / Status vs. CommFor Training | Remote ZIP (MB) | Streamed (MB) | Sampled |
|---|---|---:|---:|---|
| `FLUX1-dev` | Rectified Flow Transformer (unseen) | 8,778.4 | 19.29 | 7 real + 7 AI |
| `SD3` | MMDiT (unseen) | 9,977.6 | 23.71 | 7 real + 7 AI |
| `Midjourney` | Commercial closed (unseen) | 8,999.9 | 30.19 | 7 real + 7 AI |
| `DALLE-3` | Commercial closed (unseen) | 8,955.3 | 24.80 | 7 real + 7 AI |
| `Imagen3` | Commercial closed (unseen) | 10,103.4 | 26.58 | 7 real + 7 AI |
| `CommunityAI` | In-the-wild unknown generators | 6,169.7 | 12.50 | 7 real + 7 AI |
| `SocialRF` | Social-media real vs. AI (stress test) | 23,697.1 | 39.02 | 7 real + 7 AI |
| **Total** | | **76,681.4** | **176.10** | **49 real + 49 AI** |

---

## 2. Verified Upstream Preprocessing & Label Mapping

Verified verbatim from `JeongsooP/Community-Forensics` (`dataloader.py`, `models.py`, `custom_transforms.py`) prior to running inference:

| Parameter | Verified Upstream Value |
|---|---|
| `determine_resize_crop_sizes(input_size=384)` | `resize_size = 440`, `crop_size = 384` |
| Resize transform (`mode="test"`) | `transforms.Resize(440, interpolation=BILINEAR)` *(fixes our earlier `384`/`BICUBIC` draft)* |
| Crop transform | `transforms.CenterCrop(384)` |
| Color & tensor conversion | `RGB`, `ToTensor()` (`[0.0, 1.0]`, `float32`) |
| Normalization (ImageNet) | `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]` |
| Architecture | `vit_small_patch16_384.augreg_in21k_ft_in1k`, `head = nn.Linear(384, 1, bias=True)` (`strict=True` load) |
| Label mapping | `0 = real` (`0_real/`), `1 = fake / AI-generated` (`1_fake/`) |
| Output probability | `P(AI) = torch.sigmoid(logit)` |
| Decision threshold | **`0.50` fixed** — **not tuned on test data** |

---

## 3. Overall Evaluation Results (Fixed Threshold `0.50`)

| Metric | `CommFor-384` (All 7, `n=98`) | `CommFor-384` (Excl. `SocialRF`, `n=84`) | `CIFAKE ResNet32` *(OOD High-Res Ref., `n=98`)* |
|---|---:|---:|---:|
| Accuracy | **0.8265** | **0.8333** | 0.5408 |
| Precision | **0.9706** | **0.9667** | 0.5769 |
| Recall / TPR | **0.6735** | **0.6905** | 0.3061 |
| F1-Score | **0.7952** | **0.8056** | 0.4000 |
| **ROC-AUC** | **0.9675** | **0.9677** | 0.6256 |
| Confusion Matrix `[[TN, FP], [FN, TP]]` | `[[48, 1], [16, 33]]` | `[[41, 1], [13, 29]]` | `[[38, 11], [34, 15]]` |
| False-Positive Rate (FPR) | **0.0204** (`1/49`) | **0.0238** (`1/42`) | 0.2245 (`11/49`) |
| False-Negative Rate (FNR) | **0.3265** (`16/49`) | **0.3095** (`13/42`) | 0.6939 (`34/49`) |
| Brier Score | **0.1399** | **0.1346** | 0.3550 |
| ECE (10-bin) | **0.1678** | **0.1595** | 0.3460 |
| Avg / Median CPU ms | 246.4 / **144.7 ms** | 262.6 / **144.6 ms** | 15.0 / 9.0 ms |

*Note:* `CIFAKE ResNet32` is shown strictly as an **out-of-domain high-resolution reference** (trained only on `32×32` CIFAR-10 vs. SD v1.4). Its in-domain `32×32` accuracy remains `94.35%` (official test set `n=20,000`).

### Score Distribution (Raw `sigmoid(logit)`, `CommFor-384`)
- **Real (`n=49`):** median = `0.00008`, 90th pct = `0.01126`, 95th pct = `0.02237`, max = `0.99791` (single `256×256` FP).
- **AI (`n=49`):** 10th pct = `0.04386`, 25th pct = `0.33075`, median = `0.92453`, 90th pct = `0.99997`, max = `0.99999`.

---

## 4. Per-Generator & Per-Real-Source Breakdown

*(Note: In `AIGIBench`, each subset pairs `7` AI images from that generator/platform with `7` real benchmark images from its `0_real/` folder. Per-camera/dataset origin metadata for individual `0_real/` images is not embedded inside the ZIP files.)*

| Subset | Real Format (JPEG/PNG) | Acc @ 0.50 | AI Recall (TPR) | AI Mean `P(AI)` | Real FPR | Real Mean `P(AI)` | `CommFor-384` AUC | `CIFAKE` OOD AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FLUX1-dev`** | 6 / 1 | **1.000** | **1.000** (`7/7`) | 0.996 | **0.000** (`0/7`) | 0.004 | **1.000** | 0.898 |
| **`SD3`** | 6 / 1 | **0.857** | 0.714 (`5/7`) | 0.724 | **0.000** (`0/7`) | 0.001 | **1.000** | 0.367 |
| **`Midjourney`** | 0 / 7 | **0.857** | 0.714 (`5/7`) | 0.718 | **0.000** (`0/7`) | 0.001 | **1.000** | 0.694 |
| **`DALLE-3`** | 4 / 3 | 0.786 | 0.714 (`5/7`) | 0.779 | 0.143 (`1/7`) | 0.143 | 0.918 | 0.796 |
| **`Imagen3`** | 4 / 3 | 0.714 | **0.429** (`3/7`) | **0.355** | **0.000** (`0/7`) | 0.001 | 0.939 | 0.673 |
| **`CommunityAI`** | 7 / 0 | 0.786 | 0.571 (`4/7`) | 0.570 | **0.000** (`0/7`) | 0.003 | 0.939 | 0.551 |
| **`SocialRF`** | 0 / 7 | 0.786 | 0.571 (`4/7`) | 0.556 | **0.000** (`0/7`) | 0.009 | **0.959** | 0.388 |

### Format Confounding Control Check (`PNG` vs `JPEG`)
Across the full `n=98` sample, `49/49` AI images were `PNG`, while `27/49` real images were `JPEG` and `22/49` were `PNG`. To verify `CommFor-384` is **not** merely exploiting a `PNG` vs. `JPEG` shortcut:
- **PNG-only subset (`22` real PNG + `49` AI PNG):** **`0/22` real false positives (`0.0%` FPR)**, **`ROC-AUC = 0.9852`**, **`F1 = 0.8049`**.
- **Fully PNG-matched subsets:** `Midjourney` (`7/7` PNG real vs. `7/7` PNG AI) achieved **`AUC = 1.000`**, and `SocialRF` (`7/7` PNG real vs. `7/7` PNG AI) achieved **`AUC = 0.959`**.

---

## 5. Error Analysis

### False Positive (`1 / 49` real images)
- `DALLE-3/0_real/27992.jpg` (`256×256`, `JPEG`): `CommFor-384 P(AI) = 0.9979` (`CIFAKE P(AI) = 0.0714`).
  - **Notable pattern:** This is the **smallest** real image in the entire sample (`256×256`, upscaled to `440×440` before cropping `384×384`). On all **`48/48` larger real images** (`>256 px`), plus all `30/30` CASIA V2 real photos tested earlier (**`78` real photos total**), `CommFor-384` produced **`0` false positives at `0.50`**.

### False Negatives (`16 / 49` AI images @ fixed `0.50`)
- **Borderline underconfident scores (`0.15`–`0.43`, `7` images):** `Midjourney_2483` (`0.431`), `SocialRF_2285` (`0.401`), `CommunityAI_1474` (`0.392`), `DALLE-3_1969` (`0.331`), `Imagen3_318` (`0.202`), `SD3_2252` (`0.174`), `DALLE-3_3638` (`0.156`).
- **Hard misses (`< 0.07`, `9` images):** `Imagen3_709` (`0.0005`), `CommunityAI_3307` (`0.0013`), `Imagen3_4362` (`0.0039`), `SocialRF_1584` (`0.0075`), `SD3_1304` (`0.0109`), `Midjourney_611` (`0.0439`), `SocialRF_1161` (`0.0543`), `Imagen3_3783` (`0.0578`), `CommunityAI_2032` (`0.0670`).

These hard misses confirm that **even strong pretrained CVPR 2025 detectors are NOT universal AI detectors** — particularly on `Imagen3`, in-the-wild `CommunityAI`, and social-media-recompressed `SocialRF`.

---

## 6. Critical Limitations

1. **Sample size:** `n = 98` (`7 + 7` per subset) gives tight directional evidence (`AUC = 0.9675`) but wide per-subset confidence intervals (`1` image = `14.3%`). Do not over-interpret small differences between `0.714` and `0.571` per subset.
2. **JPEG-recompression robustness on AI images not yet tested:** All `49/49` sampled AI images were saved as `PNG`. Before relying on `CommFor-384` for WhatsApp/JPEG-compressed AI uploads, test its recall after JPEG Q75/Q50 re-encoding on a separate validation set.
3. **Miscalibration / conservative raw probabilities (`ECE = 0.1678`, `Brier = 0.1399`):** Raw `sigmoid(logit)` under-predicts positive probability on harder unseen generators. Do **not** present raw `0.20` as "only 20% chance of AI" or tune thresholds on this test set.
4. **Low-res upscaling sensitivity:** `256×256` real image triggered the only FP (`0.9979`), consistent with the earlier `32×32` `CIFAKE` failure (`58.3%` acc). High-res routing should require `min(w, h) ≥ 384` (or explicitly flag `256–383` px as low-res / caution).
5. **Center-crop coverage:** `CenterCrop(384)` after `Resize(440)` discards outer margins on wide/tall aspect ratios.
6. **Non-commercial benchmark license:** `AIGIBench` is `cc-by-nc-sa-4.0` (strictly evaluation-only; never train on it). `OwensLab/commfor-model-384` weights are **MIT**.

---

## 7. Preservation Confirmation

- **Zero changes** made to `trained_models/*`, calibration JSONs, `backend/*`, `frontend/*`, Evidence Fusion, thresholds, or `Downloads/imagenet_glide-009.z01`.
- `OwensLab/commfor-model-384` remains isolated in `candidate_models/commfor-model-384/`.
- `generalized_aigen_colab.zip` remains untouched as backup (Colab/Kaggle training is **not** needed).

---

## 8. Recommendation & Next Steps (Awaiting Approval)

`CommFor-384` passed the independent positive-class generalization test with strong cross-benchmark ranking (`ROC-AUC = 0.9675`, `Precision = 0.9706`, `FPR = 2.0%`, `0.0%` FPR on PNG-only real photos). **Before integrating it into live Evidence Fusion**, I recommend approval for a **lightweight, principled integration plan**:

1. **Disjoint validation calibration & JPEG-compression check (~2 min):** Stream a **separate, disjoint** set of ~100–140 images (`seed ≠ 20261226`, e.g. from `AIGIBench` excluding all 98 SHAs above) to:
   - Measure **AI-class JPEG recompression robustness** (PNG → JPEG Q85 / Q65).
   - Fit **validation-only temperature scaling + operating thresholds** (including an uncertain/borderline band rather than forcing binary `0.50`).
   - Keep this 98-image test set **strictly untouched** for final reporting.
2. **Integrate as Detector 3 (`HighResAIGeneratedDetector`) — completely independent:**
   - `CASIA V2 EfficientNet-B0` → image manipulation / splicing / copy-move ONLY.
   - `CIFAKE ResNet32` → native low-res (`≤64 px`) AI detection (`OUT OF DOMAIN` for high-res).
   - `CommFor-384` (MIT, `87.3 MB`) → high-res (`min(w, h) ≥ 384 px`, with caution note for `256–383 px`) AI-generated image detection (`OUT OF DOMAIN` for `≤64 px`).
   - Surface calibration status, model version, domain status, JPEG/compression caveat, and explicit "not universal" disclaimer in API, UI, and PDF reports.

**Stopping here per instructions.** Please let me know if you approve proceeding to validation-only calibration/JPEG testing and Detector 3 integration.
