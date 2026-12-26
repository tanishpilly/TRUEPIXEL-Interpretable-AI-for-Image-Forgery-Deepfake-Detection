# TRUEPIXEL — Phase 1: Generalization Evaluation Plan

**Date:** 2026-12-26  
**Rule:** A random image split from the training dataset is **NEVER** accepted as sufficient proof of generalization.

---

## 1. Eight Mandatory Evaluation Suites (Strictly Untouched)

| Suite | Purpose | Example Sources | Split Isolation Rule |
| --- | --- | --- | --- |
| **1. Known-Generator Test** | Measure in-distribution ceiling on training generator families | Held-out split of `SD v1.4/v1.5`, `ADM`, `VQDM`, `Wukong`, `BigGAN` | Zero MD5 / near-dup / source-ID / prompt overlap with train |
| **2. Unseen-Generator Test (PRIMARY!)** | True cross-generator generalization | **Midjourney**, **GLIDE**, **FLUX.1**, **SD3** (`GenImage++` test-only), **DALL-E 3 / Imagen** (`AIGIBench`) | **Generator families NEVER appear in train, val, or calibration!** |
| **3. Unseen Image Categories** | Rule out semantic/object bias | Hold out e.g. posters, indoor scenes, text/graphics, food/portraits | Category-grouped holdout |
| **4. High-Resolution Images** | Test native `≥ 1024×1024` uploads without squish | High-res camera RAW/JPEG + FLUX/SD3 native outputs | Multi-patch native `224×224` vs global resize |
| **5. Resized Images** | Robustness to web downscaling | `0.75×`, `0.50×`, `0.35×` Lanczos/bilinear | Derived deterministically from untouched test sets |
| **6. JPEG-Compressed Images** | Social-media & web resilience | `Q=95, 85, 70, 50, 35` | Same test IDs across all qualities |
| **7. Blurred / Denoised Images** | Sensitivity to smoothing | Gaussian `σ = 0.5, 1.0, 1.5` | Same test IDs |
| **8. Screenshots & Social-Media** | Real-world WhatsApp/Instagram/X survival | **`AIGIBench SocialRF` / `CommunityAI`** + real WhatsApp-round-tripped photos | Strictly eval-only |

---

## 2. Metrics Reported Separately for EVERY Suite & Generator

- **Classification:** Accuracy, Precision, Recall, F1 (`ai_generated` and `real` separately), ROC-AUC, Confusion Matrix.
- **Calibration:** Expected Calibration Error (`ECE`, 10-bin), Brier Score, Negative Log-Likelihood (`NLL`), Reliability Diagram (raw vs val-only temperature-scaled).
- **Per-Generator Breakdown:** Individual table row for **every single generator** (known AND unseen) — macro-average AND worst-generator recall!
- **Per-Degradation Curve:** AUC & F1 vs JPEG quality (`95 → 35`), resize scale, and blur `σ`.
- **Efficiency:** Average CPU ms/image (and GPU ms/image if CUDA), peak RAM, checkpoint size (MB).

---

## 3. Head-to-Head Comparison: Existing `CIFAKE` vs New Generalized Candidate

On the exact same untouched independent evaluation images (both `32×32` and `≥ 224×224` suites):
- Prediction label, raw probability, calibrated probability, `domain_status`, failure cases (false positives on WhatsApp/posters, false negatives on FLUX/Midjourney), calibration ECE, and inference time.
- **Promotion Gate (MUST Pass Before Touching Evidence Fusion!):**
  1. Unseen-generator **macro ROC-AUC ≥ 0.80** (and significantly above `0.50` chance on **modern diffusion** like FLUX/SD3!).
  2. JPEG `Q=70` degradation drop **≤ 8 pp AUC**.
  3. Val-calibrated **test ECE ≤ 0.10** on unseen generators.
  4. Real-photo false-positive rate on authentic WhatsApp/natural photos **≤ 15%**.
  5. **Independent human approval** before modifying `Evidence Fusion` or API routes.

If the candidate fails any gate, it stays archived as an experimental candidate — **never promoted silently**!
