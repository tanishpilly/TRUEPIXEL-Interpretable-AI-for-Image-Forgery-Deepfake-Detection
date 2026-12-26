# TRUEPIXEL — Phase 1: Generalized AI-Gen Detector Training Plan

**Date:** 2026-12-26  
**Status:** Planning Deliverable Only — **No training started.**

---

## 1. Execution Environment Decision (`torch.cuda.is_available() == False`)

- Current Python `3.14.2` environment has **`torch 2.14.0+cpu`** (CUDA unavailable even though an **RTX 4050 Laptop GPU (`6 GB VRAM`)** is physically installed).
- **We will NOT pretend GPU training is occurring on CPU**, and we will **NOT** modify the working Python 3.14 environment.
- **Two Clean Execution Options (Recommended Order):**
  1. **Option A — Cloud GPU (Best for full-scale multi-generator training):** Google Colab / Kaggle T4 (`16 GB VRAM`) or L4 GPU. Stream curated Community Forensics + GenImage subsets directly into fast cloud ephemeral storage, save only `generalized_aigen_candidate.pt` (`~16–95 MB`) + calibration JSON + evaluation metrics back to `TRUEPIXEL/trained_models/`.
  2. **Option B — Isolated Local Python 3.12 CUDA venv (If training locally):** Install `torch+cu124`/`cu126` inside a separate `.venv_cuda` (requires ~3.5 GB disk — check free space first since `C:\` currently has **`13.71 GB` free**!).
  3. **Option C — Local CPU Pilot ONLY (Proof of Pipeline):** Tiny `4,000`-image pilot (`2K real / 2K fake`) strictly to validate data loading, generator-aware splits, patch extraction, and loss convergence before scaling up.

---

## 2. Resource, Storage & Runtime Estimates

| Stage | Dataset Size | Local Disk Needed | Device | Batch Size | Input | Est. Time / Epoch | Total Est. Time (10 ep) |
| --- | ---: | ---: | --- | ---: | :---: | ---: | ---: |
| **Stage 1: Local Pipeline Pilot** | `4,000` imgs (`2K/2K`) | `~0.6–0.9 GB` | CPU (10 thr) | `32` | `224×224` patch | `~2.5–3.5 min` | `~25–35 min` |
| **Stage 1: Local Pipeline Pilot** | `4,000` imgs (`2K/2K`) | `~0.6–0.9 GB` | RTX 4050 (AMP) | `48` | `224×224` patch | `~12–18 sec` | `~2–3 min` |
| **Stage 2: Multi-Generator Run** | `40,000` imgs (`20K/20K`) | `~4–6 GB` *(use Cloud!)* | Colab T4 / L4 (AMP) | `64` | `224×224` patch | `~45–75 sec` | `~8–13 min` |
| **Stage 3: Diverse Generalization Run** | `100,000+` imgs | `~12–20 GB` *(Cloud ONLY!)* | Cloud L4 / A100 | `64–128` | `224×224` patch | `~1.5–2.5 min` | `~18–25 min` |

---

## 3. Planned Training Configuration (Both Pilot & Full)

| Hyperparameter | `EfficientNet-B0` (Global / Patch) | `ResNet50` (Baseline) |
| --- | --- | --- |
| **Optimizer** | `AdamW` (`weight_decay=3e-4`) | `AdamW` (`weight_decay=5e-4`) |
| **Learning Rate** | `2e-4` (head `5e-4`, backbone fine-tune) | `1e-4` (head `3e-4`) |
| **Scheduler** | `CosineAnnealingLR` (1-epoch linear warmup) | `CosineAnnealingLR` |
| **Loss** | Class-weighted `CrossEntropyLoss(label_smoothing=0.04)` | Same |
| **Max Epochs / Early Stopping** | `15–20` epochs; early stop `patience=4` on **val composite (`0.5·F1 + 0.5·unseen_gen_AUC`)** | Same |
| **Calibration** | Validation-only Temperature Scaling (`scipy.optimize.minimize_scalar` NLL) | Same |
| **Reproducibility** | Fixed seed `42`, saved split manifest JSON, exact per-generator counts | Same |
| **Checkpoint Outputs** | `trained_models/generalized_aigen_candidate.pt` + `generalized_aigen_temperature.json` | Separate backup `.pt` |

---

## 4. Storage Safety Guardrails
- Keep at least **`≥ 5 GB` free disk** on `C:\` at all times.
- Stream datasets with `datasets.load_dataset(..., streaming=True)` — materialize only the exact capped subset needed (`≤ 2.0 GB` locally).
- Never delete or overwrite `datasets/CASIA2/`, `datasets/CIFAKE/`, `casia_forgery_grouped_v2.pt`, `casia_forgery_best.pt`, or `cifake_aigen_best.pt`.
- Stop training automatically if RAM free drops below `1.0 GB` or disk free drops below `4.0 GB`.
