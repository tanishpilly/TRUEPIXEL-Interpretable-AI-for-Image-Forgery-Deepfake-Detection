# TRUEPIXEL — Demo Sample Manifest

Prepared: `2026-12-26T08:50:18.720163+00:00` | Location: `runtime/demo_samples/`

All CASIA samples come strictly from the **untouched V2 source-grouped test split** (0 host & 0 donor overlap with training). All CIFAKE samples come strictly from the **official CIFAKE test split**. Original dataset files remain untouched.

| Case | Demo File | Original File | Dataset & Split | Ground Truth | Size | SHA-256 (prefix) | Live Verdict |
| --- | --- | --- | --- | --- | :---: | --- | --- |
| `A_authentic_casia` | `A_casia_authentic.jpg` | `Au_txt_00096.jpg` | CASIA 2.0 — V2 grouped test split (0 source/donor leak) | authentic (Au) | `384x256` | `7a408b28ba87e057…` | **Likely authentic** |
| `B_splicing_casia` | `B_casia_splicing.png` | `Tp_D_NRN_S_N_nat20020_nat20023_01524.tif` | CASIA 2.0 — V2 grouped test split (0 source/donor leak) | tampered splicing (Tp_D) | `800x521` | `dd9cc891a12a73ec…` | **Likely manipulated** |
| `C_copymove_casia` | `C_casia_copymove.png` | `Tp_S_NNN_S_B_nat20020_nat20020_02220.tif` | CASIA 2.0 — V2 grouped test split (0 source/donor leak) | tampered copy-move (Tp_S) | `800x521` | `46b8ebb17f9e777e…` | **Likely manipulated** |
| `D_cifake_real` | `D_cifake_real.jpg` | `0000 (10).jpg` | CIFAKE — Official CIFAKE test split (32x32) | real (REAL) | `32x32` | `21da8beb21010816…` | **Inconclusive** |
| `E_cifake_fake` | `E_cifake_fake.jpg` | `0 (10).jpg` | CIFAKE — Official CIFAKE test split (32x32) | ai_generated (FAKE) | `32x32` | `209eb4ca7aee5faf…` | **Likely AI-generated** |
| `F_ambiguous_casia` | `F_casia_ambiguous.jpg` | `Tp_D_CRN_S_N_ani10184_ani10206_12421.jpg` | CASIA 2.0 — V2 grouped test split (0 source/donor leak) | splicing_Tp_D (borderline ~0.5) | `637x387` | `07abc12e8d306058…` | **Inconclusive** |

## Live Detector Outputs (Val-Calibrated Scores)

| Case | CASIA V2 (`EfficientNet-B0`) | CIFAKE (`CifakeResNet32`) | Uncertainty Flags |
| --- | --- | --- | --- |
| `A_authentic_casia` | `0.1031` (`authentic`) | `0.0407` (`real`) | `cifake_resolution_mismatch, no_validated_pixel_localization` |
| `B_splicing_casia` | `0.8676` (`tampered`) | `0.0080` (`real`) | `cifake_resolution_mismatch, lossless_ela_caveat, no_validated_pixel_localization, detector_forensics_divergence` |
| `C_copymove_casia` | `0.8124` (`tampered`) | `0.0062` (`real`) | `cifake_resolution_mismatch, lossless_ela_caveat, no_validated_pixel_localization, detector_forensics_divergence` |
| `D_cifake_real` | `0.3531` (`authentic`) | `0.0032` (`real`) | `borderline_forgery_score, low_resolution, no_validated_pixel_localization` |
| `E_cifake_fake` | `0.1669` (`authentic`) | `0.9983` (`ai_generated`) | `low_resolution, no_validated_pixel_localization` |
| `F_ambiguous_casia` | `0.5082` (`tampered`) | `0.6741` (`ai_generated`) | `borderline_forgery_score, cifake_resolution_mismatch, no_validated_pixel_localization` |