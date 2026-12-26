# TRUEPIXEL — Phase 1: Generalized AI-Generated Image Detector Design

**Date:** 2026-12-26  
**Target Checkpoint (Separate from CIFAKE):** `trained_models/generalized_aigen_candidate.pt`  
**Target Calibration File (Separate):** `trained_models/generalized_aigen_temperature.json`

---

## 1. Why Existing `CifakeResNet32` Cannot Generalize
- Trained exclusively on `32×32` CIFAR-10 real photos vs `Stable Diffusion v1.4`.
- Downscaling a `1024×1536` photograph to `32×32` discards **99.93%** of pixels, erasing high-frequency synthesis fingerprints, upsampling checkerboards, VAE artifacts, and JPEG quantization residuals.
- **Policy:** `cifake-resnet32-v1-20261226` remains 100% intact for native `32×32` CIFAKE inference.

---

## 2. Candidate Architectures Compared

| Candidate | Params | Input Strategy | Strengths for Cross-Generator Detection | Risks / Limitations | Verdict |
| --- | ---: | --- | --- | --- | --- |
| **A. `ResNet50` (global)** | ~25.6M | Multi-crop / `256–384` | Classic baseline (Wang et al. CNNSpot). Strong local capacity. | Heavy on CPU; prone to overfitting ImageNet **semantic content** (objects/scenes) rather than generation artifacts. | Baseline only |
| **B. `EfficientNet-B0` (global)** | ~4.0M | Native high-res random crop **`256×256`** (no blind squishing!) | **3×–6× lighter**, fast CPU inference (~21 ms/img), good regularization, proven inside TRUEPIXEL V2. | Global pooling can still latch onto scene/color bias if training generators share narrow semantics. | **Strong Candidate #1 (Baseline + Production)** |
| **C. Patch-Based CNN (`Multi-Patch ResNet18 / EfficientNet-B0` + Top-K / Log-Odds Aggregation)** | ~4M–11M | Extract **`N` native-resolution `224×224` non-resized patches** (no squish, no destructive downscale!) | **Best theoretical cross-scene & cross-resolution generalization** (Chai et al. / PatchForensics): forces the model to examine **micro-textures, VAE/GAN upsampling residuals, noise uniformity** instead of object semantics or aspect ratio! Handles `728×1600` WhatsApp photos & `1024×1536` posters natively! | Slightly slower inference (`N=5` patches ≈ 5× single pass, still ~100 ms CPU / <15 ms RTX 4050). Needs careful aggregation so 1 weird smooth sky patch doesn't trigger a false positive. | **Recommended Candidate #2 (Cross-Generator Champion)** |
| **D. Frozen Semantic/VFM Probe (Future Option — `CLIP ViT-L/14` linear probe, UnivFD-style)** | ~1K trainable (large frozen base) | `224×224` | Remarkable unseen-generator zero-shot generalization (Ojha et al. CVPR 2023). | Base weights are ~1.7 GB (tight against `13.71 GB` free disk) and slow on CPU without RTX 4050 CUDA. | Cloud / Phase-2 stretch goal |

---

## 3. Recommended Exact Preprocessing Pipeline (Preserves Forensic Information!)

1. **EXIF orientation transpose + strict `.convert("RGB")`** (never BGR!).
2. **NO destructive squishing (`Resize(224,224)`)!**
   - **Training:**
     - If `min(H, W) < 256`: gentle upscale only to `256` short edge (flag low-res!).
     - Random native-resolution **patch crop `224×224`** (`scale=(1.0, 1.0)` on native pixels!).
     - Forensic-safe augmentations:
       - `RandomHorizontalFlip(p=0.5)`
       - `RandomJPEGRecompress(p=0.5, Q=[55, 96])` *(critical so WhatsApp/social-media compression doesn't cause false positives or collapse!)*
       - Mild `GaussianBlur(p=0.15, σ=[0.3, 1.0])`
       - Mild `Resize-down-up(p=0.25, scale=[0.6, 0.95])`
       - **Avoid** heavy color distortion or aggressive warping that erases generator frequency signatures!
   - **Inference (Multi-Patch Native Aggregation):**
     - Extract **`5` native `224×224` patches** (4 corners/quadrants or stratified variance-rich regions + center crop — *no aspect-ratio squishing!*).
     - Compute per-patch logit `z_i`, aggregate via **mean logit** (robust to single smooth sky/text patches) + report **patch variance** as an extra uncertainty cue!
     - Store `domain_status`:
       - `in_domain` (`min(H, W) ≥ 224` natural photo / AI image)
       - `low_resolution` (`64 < min(H, W) < 224`)
       - `out_of_domain_tiny` (`max(H, W) ≤ 64` → route to `CIFAKE` instead!)

---

## 4. Future Dual-Model Integration Contract (No Changes Made Now)

```
Detector 1: cifake_detector      -> cifake-resnet32-v1-20261226       (domain: native 32x32 CIFAKE)
Detector 2: generalized_aigen    -> gen-aigen-patch-v1-<date>         (domain: >=224px diverse generators)
Detector 3: forgery_detector     -> casia2-efficientnet_b0-grouped-v2 (domain: editing/splicing/copy-move)
```

Every detector independently exposes:
- `model_version`
- `raw_score` (uncalibrated softmax)
- `calibrated_score` (val-only Temperature Scaling)
- `domain_status` (`in_domain` | `low_resolution` | `out_of_domain_tiny` | `aspect_ratio_shift`)
- `availability` (`completed` | `unavailable` | `error`)
- `inference_ms`
- *(Patch model also exposes `patch_scores` + `patch_std` for explainability!)*

**Evidence Fusion Guarantee:**
- Out-of-domain models are **never** allowed to override in-domain evidence or pollute vote counts.
- `CASIA` manipulation detection **never** acts as an AI-generated image detector.
- Borderline scores or high inter-patch disagreement cleanly trigger **`Inconclusive`**.
