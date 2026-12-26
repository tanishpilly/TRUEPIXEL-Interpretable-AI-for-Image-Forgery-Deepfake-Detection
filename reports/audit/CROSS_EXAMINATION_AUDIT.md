# TRUEPIXEL — Cross-Examination Reliability Audit (`CROSS_EXAMINATION_AUDIT.md`)

**Objective:** Independently verify why demo investigation `TPX-842F9668F0` (`casia_tampered_1.jpg`) returned `stability_score = 0.9969` and `localization_stability = 0.9991`, and test whether stability genuinely reflects reliability or merely saturated softmax confidence.

---

## 1. Are Perturbations Actually Applied (No Caching Bug)?

**YES — verified by pixel-level MAE between original and transformed copies of `casia_tampered_1.jpg` (`800×600`):**

| Transform | Output Size | Pixel MAE vs Original |
| --- | :---: | ---: |
| `jpeg_q85` | 800×600 | 1.165 |
| `jpeg_q65` | 800×600 | 3.231 |
| `jpeg_q45` | 800×600 | 4.341 |
| `resize_75` | 800×600 | 5.725 |
| `resize_50` | 800×600 | 9.113 |
| `blur_08` | 800×600 | 5.382 |
| `blur_15` | 800×600 | 10.568 |
| `crop_90` | 720×540 | 51.908 |
| `crop_80` | 640×480 | 70.956 |

Zero cached outputs or skipped transforms. Each perturbation genuinely modifies the input image and executes a fresh forward + backward Grad-CAM pass.

---

## 2. Is the `0.9991` Grad-CAM Cosine Similarity a Flat-Map Artifact?

**NO — checked against an unrelated image baseline:**

| Comparison | Cosine Similarity | Pearson Correlation |
| --- | ---: | ---: |
| `tp_1` vs `tp_1 (blur σ=1.5)` | **0.9965** | **0.9796** |
| `tp_1` vs **UNRELATED** `au_1` | **0.3441** | **0.1837** |

- `tp_1` CAM stats (`7×7`): `min=0.0`, `max=1.0`, `mean=0.4846`, `std=0.2416` (not flat!).
- `au_1` CAM stats (`7×7`): `min=0.0`, `max=1.0`, `mean=0.0398`, `std=0.1678` (sparse; note `au_1`'s own perturbation stability CAM sim was only **`0.2531`**!).

So the `0.9991` similarity on `tp_1` is real **spatial consistency of a coarse `7×7` map** — NOT a bug. However, two caveats apply:
1. A coarse `7×7` map is naturally smooth and invariant to mild JPEG/resize/blur.
2. **Spatial stability of a wrong attention map is still wrong** (recall `IoU = 0.085`!).

---

## 3. Why `stability = 0.9969` Over-Flatters Prediction Reliability (12-Image Audit)

Formula audited: `stability_score = 0.60 * consistency_rate + 0.40 * max(0, 1 - min(1, mean_abs_delta / 0.50))`

| Test Image | True Label | Pred | Baseline `p` | Correct? | Stability | Flips | Mean \|Δp\| | CAM Cos |
| --- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `Au_nat_30391.jpg` | `authentic` | `authentic` | 0.0597 | Yes | 0.9689 | 0 | 0.0389 | 0.3005 |
| `Au_ani_30742.jpg` | `authentic` | `authentic` | 0.0551 | Yes | 0.9756 | 0 | 0.0306 | 0.8282 |
| **`Au_sec_20092.jpg`** | `authentic` | `tampered` | **0.9242** | **NO (FP)** | **0.9790** | **0** | 0.0263 | **0.9950** |
| **`Au_cha_10140.jpg`** | `authentic` | `tampered` | **0.8708** | **NO (FP)** | **0.9375** | **0** | 0.0781 | **0.9924** |
| `Au_cha_30093.jpg` | `authentic` | `authentic` | 0.4637 | Yes | 0.7889 | 1 | 0.1806 | 0.9697 |
| **`Au_pla_00081.jpg`** | `authentic` | `tampered` | **0.9966** | **NO (FP)** | **0.9279** | **0** | 0.0901 | **0.9745** |
| `Tp_S_CRN_S_N_sec00066...jpg` | `tampered` | `tampered` | 0.9250 | Yes | 0.9646 | 0 | 0.0442 | 0.9811 |
| `Tp_S_NND_S_N_ind00066...tif` | `tampered` | `tampered` | 0.9983 | Yes | 0.9979 | 0 | 0.0026 | 0.9922 |
| **`Tp_S_CRN_M_N_sec00039...tif`** | `tampered` | `authentic` | **0.3615** | **NO (FN)** | **0.8478** | **0** | 0.1902 | **0.8871** |
| `Tp_S_NRD_S_O_art00052...tif` | `tampered` | `tampered` | 0.9989 | Yes | 0.9984 | 0 | 0.0020 | 0.9970 |
| **`Tp_D_CNN_S_N_sec00042...tif`** | `tampered` | `authentic` | **0.3243** | **NO (FN)** | **0.8560** | **0** | 0.1800 | **0.9929** |
| `Tp_S_CNN_M_N_ind00087...tif` | `tampered` | `tampered` | 0.8814 | Yes | 0.9468 | 0 | 0.0665 | 0.9779 |

### Key Conclusions
1. **Confidently WRONG predictions are just as stable as correct ones** (`Au_sec_20092.jpg`: wrong, stability **`0.9790`**, CAM cos **`0.9950`**).
2. **Softmax saturation inflates raw probability stability:** With `T=1.0`, logit swings from `+4.0` to `+2.5` only move probability from `0.982 → 0.924`. After enabling validation-only **Temperature Scaling (`T=3.4383`)** inside `ForgeryDetector.predict()`, Cross-Examination will naturally reflect logit-scale sensitivity much more honestly!
3. **What Cross-Examination genuinely detects:** Borderline fragile predictions (`Au_cha_30093.jpg`, `stability=0.7889`, `1 flip`, `mean |Δp|=0.181`) where small web-like transforms actually change the verdict.
4. **Limitation to emphasize to judges:** Stability measures *consistency under perturbations*, **NOT accuracy, authenticity, or forensic ground truth**.
