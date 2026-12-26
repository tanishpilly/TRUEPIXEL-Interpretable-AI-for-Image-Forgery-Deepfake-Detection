# TRUEPIXEL — CIFAKE AI-Generated Image Detector Evaluation

- **Model Version**: `cifake-resnet32-v1-20261226`
- **Architecture**: `CifakeResNet32` (native `32×32` input, `1,007,650` params — NO blind 224×224 upscaling)
- **Checkpoint**: `trained_models/cifake_aigen_best.pt`
- **Training Time**: `1193.07s` (12 epochs on `cpu`)
- **Split Hygiene**: Stratified `train=20,400` / `val=3,600` carved strictly from official train set; official test set (`n=20,000`) held out exclusively for final evaluation.
- **Label Mapping**: `0 = real` (`REAL`), `1 = ai_generated` (`FAKE`)

## Official Held-Out Test Metrics

| Metric | Value |
| --- | ---: |
| **Accuracy** | `0.9435` |
| **Precision (`ai_generated`)** | `0.9399` |
| **Recall (`ai_generated`)** | `0.9477` |
| **F1 (`ai_generated`)** | `0.9438` |
| **Precision (`real`)** | `0.9473` |
| **Recall (`real`)** | `0.9394` |
| **F1 (`real`)** | `0.9433` |
| **ROC-AUC** | `0.9867` |
| **Confusion Matrix `[[TN, FP], [FN, TP]]`** | `[[9394, 606], [523, 9477]]` |

## Probability Calibration (Validation-Only Temperature Scaling)

- **Temperature `T`** (fitted strictly on validation logits): `0.9790`
- **Test ECE (10-bin)**: `0.0040` → **`0.0041`**
- **Test Brier Score**: `0.0420` → **`0.0420`**
- **Test NLL**: `0.1461` → **`0.1460`**

## Visualizations
- [`cifake_confusion_matrix.png`](cifake_confusion_matrix.png)
- [`cifake_training_curves.png`](cifake_training_curves.png)
- [`cifake_reliability_diagram.png`](cifake_reliability_diagram.png)

## Critical Limitations

- Trained exclusively on 32x32 px CIFAKE images (CIFAR-10 real vs Stable Diffusion v1.4 fake).
- Does NOT establish accuracy on modern high-resolution AI generators (Midjourney, Flux, DALL-E 3, Imagen, Sora).
- Downscaling high-resolution user uploads to 32x32 discards crucial fine-grained synthesis and camera-noise artifacts.
- Do NOT interpret a CIFAKE prediction as equivalent to real-world deepfake provenance.