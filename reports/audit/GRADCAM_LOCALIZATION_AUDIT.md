# TRUEPIXEL — Grad-CAM Localization Audit (`GRADCAM_LOCALIZATION_AUDIT.md`)

**Evaluated Subset:** All **134** matched tampered images in the held-out CASIA 2.0 test split (`Tp_D` splicing + `Tp_S` copy-move with `>= 20` foreground mask pixels at 224×224).  
**Target Layer:** `ResNet18.layer4[-1]` (7×7 spatial activation map), targeting class `1` (`tampered`).  
**Figures:**
- [`figures/gradcam_best_vs_worst.png`](figures/gradcam_best_vs_worst.png)
- [`figures/gradcam_threshold_sensitivity.png`](figures/gradcam_threshold_sensitivity.png)

---

## 1. Implementation & Alignment Verification

- **Spatial resolution:** `ResNet18.layer4[-1]` outputs a coarse `7×7` feature map, bilinearly upsampled to `224×224` (`32×32` px per single activation cell!).
- **GT mask preprocessing:** Converted to grayscale, resized to `224×224` with `NEAREST` neighbor interpolation, binarized at `> 127`.
- **Shape mismatches detected:** `2 / 134` test image/mask pairs had different native dimensions before resizing (handled consistently via 224×224 resize, zero crashes).
- **Zero / flat Grad-CAM maps detected:** `3 / 134` images (e.g., `Tp_S_CRN_S_N_ani00053_ani00053_00173.tif`, `p_tp=0.0022`, `cam_std=0.0`), occurring when ReLU on the weighted sum suppresses all negative gradients for confident false-negative samples.
- **No implementation bug caused the low IoU:** The math, hook attachment, normalization, and mask comparison are correct.

---

## 2. Quantitative Localization Results (All 134 Matched Test Tampered Images)

- **Original Training Script Metric (60-sample subset, `th=0.5`):** `Mean IoU = 0.0808`, `Mean Dice = 0.1270`, `Pointing-Game = 0.1000`.
- **Full Audit Metric (all 134 matched test `Tp`, `th=0.5`):** **`Mean IoU = 0.0850`**, **`Mean Dice = 0.1326`**, **`Pointing-Game = 0.1418`** (barely above the **`0.1024` mean GT mask area random baseline**!).

### Threshold Sensitivity Sweep (`n=134`)

| Grad-CAM Threshold | Mean IoU | Mean Dice |
| ---: | ---: | ---: |
| 0.20 | 0.0931 | 0.1439 |
| 0.30 | 0.0907 | 0.1412 |
| 0.40 | 0.0894 | 0.1387 |
| **0.50** | **0.0850** | **0.1326** |
| 0.60 | 0.0741 | 0.1185 |
| 0.70 | 0.0581 | 0.0965 |

*Even optimizing threshold across `[0.2, 0.7]` yields peak IoU of only **0.0931**.*

### Splicing vs Copy-Move Breakdown (`th=0.5`)

| Subtype | Mean IoU |
| --- | ---: |
| **Splicing (`Tp_D`)** | **0.1429** |
| **Copy-Move (`Tp_S`)** | **0.0482** (3× worse!) |

---

## 3. Why Mean IoU Is ~0.085 (Root Causes)
1. **Task mismatch:** ResNet18 was trained with **image-level binary labels only** — it never saw a single ground-truth mask during training.
2. **Coarse spatial bottleneck:** `7×7` activations cannot resolve small manipulated regions (median GT mask area in the test set is only **`3.13%`** of the image!).
3. **Shortcut / context cues:** Image-level classifiers exploit global scene context, edges, lighting, and background texture rather than tracing the forged boundary.
4. **Copy-move invisibility:** Cloned patches share identical texture/lighting with the host image, causing 3× lower overlap (`0.0482` vs `0.1429`).

---

## 4. Representative Successful & Failed Examples

| Rank | Filename | Subtype | `p(tampered)` | GT Area | IoU@0.5 | Dice@0.5 | Peak Hit? |
| --- | --- | :---: | ---: | ---: | ---: | ---: | :---: |
| Top 1 | `Tp_D_NRN_M_N_nat00028_nat00013_11053.jpg` | `Tp_D` | 0.8197 | 34.1% | **0.6600** | 0.7952 | Yes |
| Top 2 | `Tp_D_CRN_M_N_nat10160_nat10123_12068.jpg` | `Tp_D` | 0.5035 | 56.3% | **0.5634** | 0.7207 | Yes |
| Top 3 | `Tp_S_CRN_M_N_sec00039_sec00039_10484.tif` | `Tp_S` | 0.3615 | 15.1% | **0.5540** | 0.7130 | Yes |
| Low 1 | `Tp_S_CRN_S_N_ani00053_ani00053_00173.tif` | `Tp_S` | 0.0022 | 15.6% | **0.0000** | 0.0000 | No (flat CAM) |
| Low 2 | `Tp_S_CRN_S_N_sec00066_sec00066_11256.jpg` | `Tp_S` | 0.9250 | 0.6% | **0.0000** | 0.0000 | No |
| Low 3 | `Tp_S_NRD_S_O_art00052_art00052_00927.tif` | `Tp_S` | 0.9989 | 8.9% | **0.0000** | 0.0000 | No |

Notice `Low 3` (`art00052`): the classifier predicted `0.9989` tampered — **yet Grad-CAM had `0.0000` overlap with the actual manipulated region.** And `Top 1–2` succeeded mainly on very large spliced regions (34%–56% of the frame!).

---

## 5. Clear Terminology Separation (Mandatory Policy)

- **Classification:** Binary image-level score (`authentic` vs `tampered`).
- **Model Attention Visualization (Grad-CAM):** Shows where the classifier's last conv layer focused to produce its logit. **NOT pixel-level localization.**
- **Pixel-Level Manipulation Segmentation:** Requires a dedicated encoder-decoder network (e.g., UNet / SegFormer / SRM+RGB fusion) trained explicitly with pixel-level masks and Dice + BCE loss.
