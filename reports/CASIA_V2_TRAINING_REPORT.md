# TRUEPIXEL — CASIA 2.0 V2 Training Report

- **Split File:** `reports/casia_grouped_split.json` (`seed=42`)
- **Train / Val / Test Used:** `4,800` (of `8,692` available) / `1,863` / `1,863`
- **Augmentations:** Forensic-safe `ForensicJPEGAug(p=0.65, Q=[72,96])`, `RandomResizedCrop(224, scale=(0.86,1.0))`, `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.15)`
- **Loss & Optimizer:** Class-weighted `CrossEntropyLoss(label_smoothing=0.05)`, `AdamW(weight_decay=3e-4)`, `CosineAnnealingLR`, `Dropout(0.4)`
- **ResNet18 training time:** `1543.32s` (`8` epochs, best ep `7`)
- **EfficientNet-B0 training time:** `1389.03s` (`6` epochs, best ep `3`)
- **Winner Checkpoint Saved:** `trained_models/casia_forgery_grouped_v2.pt` (V1 `casia_forgery_best.pt` preserved untouched!)