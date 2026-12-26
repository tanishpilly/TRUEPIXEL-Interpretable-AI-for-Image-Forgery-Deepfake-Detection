# TRUEPIXEL — Phase 1: Generalization Dataset & Environment Audit

**Date:** 2026-12-26  
**Status:** Audit Complete — **No datasets downloaded, no training started, existing CIFAKE & CASIA models untouched.**

---

## 1. Local Environment & Resource Audit (Verified Live)

| Resource | Verified Value | Implication for Generalized Detector |
| --- | --- | --- |
| **Free Disk (`C:\`)** | **`13.71 GB` free** (`433.41 GB` used) | **HARD CONSTRAINT:** Cannot store full GenImage, Community Forensics, or AIGIBench locally. Max safe local pilot dataset budget: **`≤ 2.5–3.5 GB`**. |
| **RAM** | `15.63 GB` total (**`4.92 GB` free** currently) | Use streaming / on-disk DataLoader with small caches and `batch_size=16–32` (no huge RAM preloads). |
| **CPU** | Intel Core i7-13620H (`10` cores / `16` threads) | PyTorch CPU uses `10` threads. Viable only for **small pilot runs** (`≤ 4K–6K` images) or frozen-backbone linear probes. |
| **NVIDIA GPU** | **RTX 4050 Laptop GPU** (`6,141 MiB` total, `4,467 MiB` free, Driver `566.26`) | Great for `ResNet50` / `EfficientNet-B0` / `PatchCNN` with AMP (`fp16`) **once CUDA PyTorch is available**. |
| **Active PyTorch** | `torch 2.14.0+cpu` (`cuda: False`), `torchvision 0.29.2+cpu`, `timm 1.0.32`, `transformers 5.17.0` | **CUDA is NOT currently active** on Python 3.14. To use the RTX 4050 safely, create a **separate Python 3.12 venv** with CUDA PyTorch (`+cu124`/`+cu126`) without touching the live TRUEPIXEL Python 3.14 environment. |

---

## 2. Existing Local Datasets & Preserved Checkpoints

| Asset | Size on Disk | Status | Policy |
| --- | ---: | --- | --- |
| `datasets/CASIA2/` | `3,356.07 MB` | Extracted & audited (`12,614` valid images) | Untouched (manipulation detection only — NOT AI-gen) |
| `datasets/CIFAKE/` | `105.59 MB` | Extracted & audited (`120,000` `32×32` JPEGs) | Untouched (`cifake-resnet32-v1-20261226`, **94.35%** official test acc) |
| `datasets/GenImage/` | `0.00 MB` | Empty | Do not extract incomplete `.z01` here |
| `Downloads/imagenet_glide-009.z01` | `3.00 GiB` | **Incomplete multipart archive** (`PK\x07\x08`, missing `.z02`–`.zip` EOCD) | **DO NOT USE** as a dataset; preserve or remove only with explicit user approval |
| `trained_models/` | `120.46 MB` | `casia_forgery_grouped_v2.pt`, `casia_forgery_best.pt` (V1 rollback), `cifake_aigen_best.pt` | **100% preserved & untouched** |
| `runtime/` | `149.34 MB` | SQLite DB, demo samples, generated overlays & PDFs | Preserved |

---

## 3. External Candidate Dataset Comparison

| Dataset | Official Source | Download Method | License | Scale / Storage | Generators Covered | Train / Test Suitability | Fits `13.7 GB` Local Disk? |
| --- | --- | --- | --- | --- | --- | --- | :---: |
| **GenImage** | [GenImage-Dataset/GenImage](https://github.com/GenImage-Dataset/GenImage) | GitHub links / Baidu / Google Drive multipart zips; HF mirrors (`nebula/GenImage-arrow`, `jzousz/GenImage`) | **CC BY-NC-SA 4.0** (non-commercial research) | ~1.33M real (ImageNet) + ~1.35M fake (hundreds of GB full) | **7–8:** Midjourney, SD v1.4, SD v1.5, ADM, GLIDE, Wukong, VQDM, BigGAN | **Good** for multi-generator training (subset) + hold-out generator eval (e.g., hold out Midjourney & BigGAN) | **Streaming / small curated subset ONLY (`≤ 2 GB`)** |
| **Community Forensics** (CVPR 2025) | `OwensLab/CommunityForensics`, `-Small`, `-Eval` on Hugging Face | `datasets.load_dataset(..., streaming=True)` (Parquet shards) | **Non-commercial research / CC BY-NC-SA 4.0** | Full: **2.7M imgs (~1.1 TB)**; Small: **278K real + 278K fake (~278 GB)**; Eval: **~206 GB** | **4,803 generators** (thousands of open-source LDMs, commercial models, pixel diffusion, GANs) | **Best-in-class** for true cross-generator training (Small streamed) & eval (`CompEval`) | **NO locally — `streaming=True` pilot or Cloud GPU ONLY** |
| **GenImage++** (NeurIPS 2025) | `Lunahera/genimagepp` (HF) / `Anahera/Genimage-plus-plus` (ModelScope) | Selective `.tar.zst` bundles / HF streaming | Non-commercial academic research | Multi-style `.tar.zst` bundles | **Flux.1** (multi-style), **Stable Diffusion 3 (SD3)** | **TEST-ONLY benchmark!** Never use for training. Ideal for unseen modern-generator eval | **Eval subset via streaming/selective pull ONLY** |
| **AIGIBench** (NeurIPS D&B) | [HorizonTEL/AIGIBench](https://github.com/HorizonTEL/AIGIBench) | GitHub + Hugging Face | Research / component-specific CC BY-NC-SA | **~237 GB** (train + 25 test subsets) | Midjourney v6, SD 3/XL/1.4/1.5/2.1, Imagen, DALL-E 3, FLUX.1 (Dev/Schnell), StyleGAN-XL, ProGAN, InstantID, FaceSwap, **`CommunityAI`**, **`SocialRF`** | **Top-tier evaluation** (includes in-the-wild social-media AI images!) + curated GAN/diffusion subset | **NO full download — stream/select tiny eval subsets** |

---

## 4. Recommended Dataset Strategy (Fits `13.71 GB` Disk Safely)

1. **DO NOT** download full GenImage, Community Forensics, or AIGIBench onto this laptop.
2. **Pilot Training Pool (≤ `2.0 GB` local cache via HF `streaming=True`):**
   - Stream a **strictly balanced multi-generator subset** (e.g., **4,000 real + 4,000 AI-generated**):
     - **REAL:** Diverse high-res natural photos spanning ImageNet/COCO/open photography across categories, resolutions, and JPEG compression levels.
     - **AI-GENERATED (seen training generators):** Balanced across **multiple architectures** — e.g. `SD v1.4/v1.5`, `ADM`, `VQDM`, `Wukong`, and `BigGAN` (GAN + diffusion diversity!).
3. **Strictly Held-Out Unseen-Generator Test Set (never seen in training/val/calibration):**
   - **Midjourney**, **GLIDE**, **FLUX.1 / SD3** (from **GenImage++** test-only benchmark), and **in-the-wild social-media samples** (from **AIGIBench `SocialRF` / `CommunityAI`** where accessible via streaming).
4. **Deduplication & Leakage Prevention:** MD5 + perceptual `dHash`/`pHash` + source-ID + prompt/metadata checks across ALL splits; zero generator overlap between train and unseen-generator test!

> **Recommendation:** For full-scale multi-generator training (>50K images), use **Google Colab / Kaggle free T4/P100/L4 GPU** or a cloud GPU, then bring only the compact **`~16–95 MB` checkpoint** (`trained_models/generalized_aigen_candidate.pt`) and calibration JSON back to TRUEPIXEL!
