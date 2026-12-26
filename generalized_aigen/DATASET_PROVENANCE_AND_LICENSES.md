# TRUEPIXEL — Generalized AI-Gen Dataset Provenance & License Registry

**Status:** Phase 2 Preparation (Pilot Only — No full downloads performed on local laptop)

---

## 1. Training-Eligible Sources (Non-Commercial Research Only)

| Dataset | Official Repository | License / Terms | How Accessed in Pilot | Generator Split Role |
| --- | --- | --- | --- | --- |
| **Community Forensics (`Small`)** | `OwensLab/CommunityForensics-Small` (CVPR 2025, Park & Owens) | **Non-commercial research & educational use only** (`CC BY-NC-SA 4.0` / academic terms on HF) | `datasets.load_dataset(..., streaming=True)` (Parquet shards; 0 full download!) | Primary diverse training generators + generator-disjoint validation/unseen holdouts |
| **GenImage** | [GenImage-Dataset/GenImage](https://github.com/GenImage-Dataset/GenImage) (mirrors: `nebula/GenImage-arrow`, `jzousz/GenImage`) | **CC BY-NC-SA 4.0** (non-commercial research only) | Selective streaming of specific generator splits only | Seen train subset (`SD v1.4/1.5`, `ADM`, `VQDM`, `BigGAN`); **hold out `Midjourney` & `GLIDE` strictly as UNSEEN!** |

## 2. Strictly HELD-OUT Test-Only Benchmarks (Firewall Enforced in Code!)

`generalized_aigen/dataset_streaming.py::assert_not_test_only_benchmark()` blocks any attempt to pass these repositories into training or validation:

| Dataset | Official Repository | License | Allowed Use | Generators |
| --- | --- | --- | --- | --- |
| **GenImage++** (NeurIPS 2025) | `Lunahera/genimagepp` / ModelScope `Anahera/Genimage-plus-plus` | Non-commercial academic research | **FINAL TEST-ONLY** | FLUX.1 (multi-style), Stable Diffusion 3 |
| **AIGIBench** (NeurIPS D&B) | [HorizonTEL/AIGIBench](https://github.com/HorizonTEL/AIGIBench) | Research / component-specific CC BY-NC-SA | **FINAL TEST-ONLY** | Midjourney v6, FLUX.1, SD3/XL, DALL-E 3, Imagen, StyleGAN-XL, **`SocialRF`**, **`CommunityAI`** |

## 3. Preserved Local Datasets (Untouched)
- **`datasets/CASIA2/`** — Image manipulation only (`Au`/`Tp`). Never used for AI-generated image classification.
- **`datasets/CIFAKE/`** — Native `32×32` CIFAR-10 vs SD v1.4 (`cifake-resnet32-v1-20261226`). Preserved intact.
- **`Downloads/imagenet_glide-009.z01`** — Incomplete `3.00 GiB` multipart segment. Preserved untouched; **never** used as a dataset.

## 4. Attribution & Commercial-Use Restriction
Because both **Community Forensics** and **GenImage** carry non-commercial research licenses (`CC BY-NC-SA 4.0`), any checkpoint trained on them (`generalized_aigen_candidate.pt`) is strictly for **non-commercial research, education, and hackathon demonstration**.
