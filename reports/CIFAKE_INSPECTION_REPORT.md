# TRUEPIXEL — CIFAKE Dataset Inspection Report

Generated: `2026-12-26T06:28:57.088931+00:00`

## 1. Archive Integrity & Safety

- **Archive**: `C:\Users\Tanish Chandra Pilly\Downloads\archive (6).zip`
- **Size**: 109,625,224 bytes (104.55 MiB)
- **Valid ZIP**: `True` | **CRC-32 Passed**: `True`
- **Total File Entries**: 120,000
- **Uncompressed Size**: 110,717,853 bytes (105.59 MiB)
- **Unsafe Path-Traversal Entries Blocked**: `0`
- **Suspicious Executable/Script Filenames**: `0`
- **Original Archive Preserved**: Yes (untouched)
- **Extracted To**: `C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL\datasets\CIFAKE`

## 2. Directory Structure & Verified Image Counts

| Split | Class | Valid Images | Corrupt | Format | Color Mode | Dimensions |
| --- | --- | ---: | ---: | --- | --- | --- |
| `train` | `REAL` | 50,000 | 0 | `{'JPEG': 50000}` | `{'RGB': 50000}` | `{'32x32': 50000}` |
| `train` | `FAKE` | 50,000 | 0 | `{'JPEG': 50000}` | `{'RGB': 50000}` | `{'32x32': 50000}` |
| `test` | `REAL` | 10,000 | 0 | `{'JPEG': 10000}` | `{'RGB': 10000}` | `{'32x32': 10000}` |
| `test` | `FAKE` | 10,000 | 0 | `{'JPEG': 10000}` | `{'RGB': 10000}` | `{'32x32': 10000}` |

- **Train Total**: 100,000 (FAKE ratio: `0.5`)
- **Test Total**: 20,000 (FAKE ratio: `0.5`)

## 3. Duplicate & Near-Duplicate Leakage Audit

- **Exact MD5 overlap (train ∩ test)**: `378`
- **Exact MD5 duplicates within train**: `920`
- **Exact MD5 duplicates within test**: `38`
- **Cross-label MD5 conflicts in train**: `0`
- **Exact 64-bit `dHash` test matches in train**: `386`
- **Perceptual near-duplicates (`dHash Hamming ≤ 4`, 1000-image test sample)**: `52` (`5.2%`)

## 4. Scientific Limitations

- Extremely low native resolution (32×32 px): real-world high-res AI images (512–2048 px) differ drastically in high-frequency detail and compression structure.
- Single synthetic generator family (Stable Diffusion v1.4 in CIFAKE) paired against CIFAR-10 real photos — does NOT represent Midjourney, Flux, DALL-E 3, Imagen, or modern diffusion/video models.
- Domain bias: CIFAR-10 32×32 natural-image categories (10 classes) vs synthetic prompts; real photos downloaded from the web have different EXIF/JPEG pipelines than CIFAR-10.
- Zero-generalization caveat: High CIFAKE test accuracy MUST NOT be claimed as real-world deepfake or AI-generated detection accuracy.