# TRUEPIXEL — CASIA 2.0 V2 Evaluation Report (Leak-Free Grouped Split)

Generated: `2026-12-26T07:56:58.462230+00:00` | Winner (selected on val only): **`EFFICIENTNET_B0`** (`casia2-efficientnet_b0-grouped-v2-20261226`)

> **Fair Comparison Notice:** V1 (`n=270` random split) had **27.8% source-photo leakage** between train and test. V2 is evaluated on the **untouched source-grouped test set** (`n=1,863`). Their raw scores are therefore NOT directly apples-to-apples — V2 is the scientifically honest benchmark.

## Architecture Comparison (Identical Grouped Splits, JPEG Q=92 Eval)

| Arch | Best Ep | Val F1 | Val AUC | Test Acc | Test F1 | Test AUC | Splicing (`Tp_D`) Recall | Copy-Move (`Tp_S`) Recall | Cal ECE | CPU Inf |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ResNet18` | `7` | `0.6714` | `0.7826` | **`0.7375`** | **`0.6855`** | **`0.8014`** | `0.7600` | `0.7289` | `0.0488` | `19.87ms` |
| `EfficientNet-B0` | `3` | `0.6891` | `0.7891` | **`0.7150`** | **`0.6849`** | **`0.7859`** | `0.7300` | `0.8038` | `0.0674` | `21.51ms` |

## Winner Detailed Confusion Matrix & Class-Wise Metrics
- **Confusion Matrix `[[TN, FP], [FN, TP]]` (JPEG Q=92):** `[[755, 381], [150, 577]]`
- **Authentic:** Precision `0.8343` | Recall `0.6646` | F1 `0.7398`
- **Tampered:** Precision `0.6023` | Recall `0.7937` | F1 `0.6849`
- **Splicing (`Tp_D`):** Recall `0.7300` | F1 vs Au `0.2635` (`n=100`)
- **Copy-Move (`Tp_S`):** Recall `0.8038` | F1 vs Au `0.6667` (`n=627`)
- **Original-format Test (`n=1,863`):** Acc `0.7016` | F1 `0.6801` | AUC `0.7847`

## Validation-Only Temperature Scaling Calibration
- **Temperature `T`:** `1.4713` (fitted strictly on validation split)
- **Test ECE:** `0.0857` → **`0.0674`**
- **Test Brier:** `0.1919` → **`0.1872`**
- **Test NLL:** `0.5645` → **`0.5490`**

## Visualizations
- [`casia_v2_confusion_matrix.png`](casia_v2_confusion_matrix.png)
- [`casia_v2_training_curves.png`](casia_v2_training_curves.png)
- [`casia_v2_reliability_diagram.png`](casia_v2_reliability_diagram.png)