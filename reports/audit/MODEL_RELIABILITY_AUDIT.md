# TRUEPIXEL — Model Reliability Audit (`MODEL_RELIABILITY_AUDIT.md`)

**Checkpoint Audited:** `trained_models/casia_forgery_best.pt` (`casia2-resnet18-v1-20261226`, ImageNet-pretrained ResNet18, `img_size=224`, CPU trained on 1,800 CASIA 2.0 images).  
**Audit Script:** [`scripts/run_reliability_audit.py`](../../scripts/run_reliability_audit.py)  
**Raw Machine-Readable Output:** [`reports/audit/audit_results.json`](audit_results.json)  
**Generated Visuals:**
- [`figures/confusion_matrices.png`](figures/confusion_matrices.png)
- [`figures/reliability_diagram.png`](figures/reliability_diagram.png)
- [`figures/threshold_and_histogram.png`](figures/threshold_and_histogram.png)

---

## 1. Metric Reproduction & Verification

Metrics were independently recalculated directly from raw checkpoint logits on the exact reproduced deterministic split (`seed=42`, `train=1,260`, `val=270`, `test=270`).

| Metric | Saved JSON (`JPEG Q=92`) | Independently Recalculated (`JPEG Q=92`) | Recalculated (`Original Format`) | Exact Match? |
| --- | ---: | ---: | ---: | :---: |
| **Accuracy** | 0.6741 | **0.6741** | 0.6852 | Yes |
| **Precision (`tampered`)** | 0.6850 | **0.6850** | 0.6761 | Yes |
| **Recall (`tampered`)** | 0.6444 | **0.6444** | 0.7111 | Yes |
| **F1 (`tampered`)** | 0.6641 | **0.6641** | 0.6931 | Yes |
| **Precision (`authentic`)** | — | **0.6643** | 0.6953 | Verified |
| **Recall (`authentic`)** | — | **0.7037** | 0.6593 | Verified |
| **F1 (`authentic`)** | — | **0.6835** | 0.6768 | Verified |
| **ROC-AUC** | 0.7491 | **0.7491** | 0.7528 | Yes |
| **Confusion Matrix `[[TN, FP], [FN, TP]]`** | `[[95, 40], [48, 87]]` | **`[[95, 40], [48, 87]]`** | `[[89, 46], [39, 96]]` | Yes |

- **Class label alignment verified:** `0 = authentic`, `1 = tampered` consistently across training, checkpoint metadata, metrics JSON, and inference (`ForgeryDetector.predict`).
- **Test set hygiene verified:** Best checkpoint selection used validation F1 strictly; test set was not touched during training, model selection, or calibration fitting.

---

## 2. CRITICAL DISCOVERY — Split Leakage Beyond MD5!

While **exact file/MD5 overlap = 0** across train/val/test, **MD5 deduplication is NOT sufficient for CASIA 2.0**:

| Leakage Check | Result | Severity |
| --- | ---: | :---: |
| Exact file path overlap | `0` | Clean |
| Exact MD5 hash overlap | `0` | Clean |
| **CASIA source-photo ID overlap (test vs train)** | **83 shared IDs** (`75 / 270` = **27.8%** of test images share a source photo with train: `12 Au`, `63 Tp`) | **HIGH** |
| **CASIA source-photo ID overlap (val vs train)** | **81 shared IDs** | **HIGH** |
| **Perceptual `dHash` near-duplicates (`Hamming ≤ 6/64`)** | **38 / 270 (14.1%)** test images | **HIGH** |

### Concrete Evidence in Top False Positives
**7 of the top 8 highest-confidence false positives** are authentic source images whose tampered derivatives existed inside the training set:
- `Au_ind_20053.jpg` → raw `p = 0.9989` (closest train: `Tp_S_NNN_S_N_ind20053_ind20053_02299.tif`, `dHash Hamming = 3`)
- `Au_nat_20074.jpg` → raw `p = 0.9978` (closest train: `Tp_S_NNN_S_N_nat20074_nat20074_02460.tif`, `dHash Hamming = 1`)
- `Au_ani_10211.jpg` → raw `p = 0.9968` (closest train: `Tp_S_CNN_S_N_ani10211_ani10211_12374.jpg`, **`dHash Hamming = 0`**)
- `Au_ind_00019.jpg` → raw `p = 0.9950` (closest train: `Tp_S_NRN_S_N_ind00019_ind00019_10710.jpg`, `dHash Hamming = 1`)
- `Au_pla_00081.jpg` → raw `p = 0.9948` (closest train: `Tp_S_NNN_S_N_pla00081_pla00081_01183.tif`, `dHash Hamming = 1`)

**Scientific implication:** Because the same scene/background appears as `Au` in test and `Tp` in train (or vice versa), the CNN partially memorized **scene identity** rather than pure manipulation artifacts. A **source-ID grouped split** (`GroupShuffleSplit` on CASIA photo IDs) is strictly required before Review 2 retraining.

---

## 3. Probability Calibration & Why Demo Score `0.9905` ≠ 99% Certainty

The live demo sample `casia_tampered_1.jpg` returned `0.9905` because raw ResNet18 logits (`[-2.016, +2.634]`) were severely overconfident after epoch 6 (`train_loss = 0.0741` vs `val_acc = 0.7111` — clear overfitting/miscalibration).

| Calibration Metric (Held-Out Test, `n=270`) | Raw Softmax (`T=1.0`) | Validation-Only Temp Scaling (`T=3.4383`) | Change |
| --- | ---: | ---: | ---: |
| **Expected Calibration Error (ECE, 10-bin)** | 0.1965 | **0.0844** | **−57.0%** |
| **Brier Score** | 0.2396 | **0.2045** | **−14.6%** |
| **Negative Log-Likelihood (NLL)** | 0.9030 | **0.5961** | **−34.0%** |
| **Val ECE (fit split only)** | 0.1722 | **0.0420** | −75.6% |
| **Accuracy / F1 / ROC-AUC (`th=0.5`)** | 0.6741 / 0.6641 / 0.7491 | **0.6741 / 0.6641 / 0.7491** | Unchanged |

- **Extreme raw overconfidence:** **151 / 270 (55.9%)** test predictions fell inside `[0.0, 0.1]` or `[0.9, 1.0]`, and **36 of those 151 (23.8%) were completely wrong**.
- In the raw `[0.9, 1.0]` bin (71 images, mean confidence **`0.9800`**), empirical tampered rate was only **`0.7183`** (71.8%).
- **Demo sample `casia_tampered_1.jpg`:** Raw softmax `0.9905` → **Val-calibrated `0.7945`**.
- **Defensible fix implemented:** Saved `trained_models/temperature_calibration.json` (fitted **strictly on the 270-image validation split**, never test) and updated `ForgeryDetector.predict()` to report the val-calibrated score alongside `raw_score` and explicit `temperature_T`.

---

## 4. Threshold Sensitivity (Raw Test Set, `n=270`)

| Threshold | Accuracy | Precision (Tp) | Recall (Tp) | F1 (Tp) | Recall (Au) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.7185 | 0.6725 | 0.8519 | 0.7516 | 0.5852 |
| 0.30 | 0.6926 | 0.6667 | 0.7704 | 0.7148 | 0.6148 |
| 0.40 | 0.6778 | 0.6667 | 0.7111 | 0.6882 | 0.6444 |
| **0.50** | **0.6741** | **0.6850** | **0.6444** | **0.6641** | **0.7037** |
| 0.60 | 0.6815 | 0.7207 | 0.5926 | 0.6504 | 0.7704 |
| 0.70 | 0.6667 | 0.7143 | 0.5556 | 0.6250 | 0.7778 |
| 0.80 | 0.6556 | 0.7234 | 0.5037 | 0.5939 | 0.8074 |
| 0.90 | 0.6148 | 0.7183 | 0.3778 | 0.4951 | 0.8519 |

> Note: Threshold `0.20` is shown for diagnostic insight only — **do not tune threshold on the test set**.

---

## 5. Subgroup Performance, Splicing vs Copy-Move & Format Bias

Train format distribution: `Au = {'.jpg': 629, '.bmp': 1}`, `Tp = {'.jpg': 248, '.tif': 382}`.  
Test format distribution: `Au = {'.jpg': 135}`, `Tp = {'.jpg': 53, '.tif': 82}`.

| Subgroup (`JPEG Q=92` Eval) | Count | Recall / Acc | Mean `p(tampered)` |
| --- | ---: | ---: | ---: |
| **Splicing (`Tp_D`)** | 53 | **77.36%** | 0.7137 |
| **Copy-Move (`Tp_S`)** | 82 | **56.10%** | 0.6046 |
| **`Tp` original `.jpg`** | 53 | **75.47%** | 0.7218 |
| **`Tp` original `.tif`** | 82 | **57.32%** | 0.5993 |
| **`Au` original `.jpg`** | 135 | **70.37%** | 0.3147 |

- Copy-move recall (**56.10%**) lags splicing recall (**77.36%**) by **21.3 percentage points** — likely because copy-move edits preserve same-image lighting, noise, and compression statistics, making them far harder for a global 224×224 RGB classifier to detect.
- JPEG recompression mitigation genuinely helped: on original-format evaluation, authentic false positives rose from `40` → `46` (`Au` recall dropped `70.4% → 65.9%`).

---

## 6. Evidence Fusion & Uncertainty Shield Audit

All 8 stress tests executed cleanly against live `build_fusion_uncertainty_and_graph()`:

- Missing `AIGeneratedDetector`: Correctly emitted `aigen_detector_unavailable` (never silently treated as "real").
- No ML detectors available: Returned **`Inconclusive`**.
- Borderline score (`0.52`): Returned **`Inconclusive`**.
- Authentic CNN vs high ORB copy-move (`0.85`): Returned **`Inconclusive`** (`authentic_vs_forensic_contradiction`).
- High CNN vs unstable Cross-Exam (`0.48`, 4 flips): Returned **`Inconclusive`** (`unstable_under_cross_exam`).
- High CNN vs low PixelDNA residuals: Returned `Likely manipulated` **with** `detector_forensics_divergence` caution flag.
- **Real gap caught & fixed:** In `auth_cnn_vs_all_high_residuals_no_cm` (`score=0.15`, `noise=0.92`, `ela=0.90`, `edge=0.88`, `copy_move=0.05`), the original code returned `Likely authentic` with no contradiction flag. **Fixed** in `backend/forensic/evidence_fusion.py`: collapsed signal-residual family `>= 0.78` now triggers `authentic_vs_forensic_contradiction` and returns **`Inconclusive`**.

---

## 7. Prioritized Improvements Before Review 2
1. **[P0] Source-ID Grouped Re-Split + Full Dataset Training:** Eliminate the 27.8% source-photo leakage and scale from `1,800` → full CASIA 2.0 (`~12,600` images) with **early stopping on val NLL/F1** and **stronger regularization / label smoothing** to curb overfitting (`loss=0.07` vs `val_acc=0.71`).
2. **[P0] Refit Temperature Scaling on Clean Group-Split Validation Set:** Never claim final calibrated probabilities until calibrated after source-grouped retraining.
3. **[P1] Train a Dedicated Pixel-Level Forgery Segmentation Model** (e.g., UNet / SegFormer / dual-stream RGB+SRM noise decoder) on the 4,981 paired CASIA 2.0 GT masks.
4. **[P1] Recover Remaining GenImage Segments** (`.z02`–`.zip`) or evaluate an independent pretrained AI-generated image detector on a separate benchmark before claiming synthetic-image detection.
5. **[P2] Evaluate on an Unseen External Benchmark** (e.g., Columbia / Coverage / CoMoFoD / NIST Nimble) — CASIA 2.0 alone does not support real-world generalization claims.
