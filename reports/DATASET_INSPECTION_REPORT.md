# TRUEPIXEL — Dataset Inspection Report

Generated: `2026-12-26T06:04:16.125636+00:00`

## 1. CASIA 2.0 (Image Forgery / Manipulation Detection)

- **Archive**: `C:\Users\Tanish Chandra Pilly\Downloads\archive (5).zip`
- **Format**: ZIP (valid: `True`, CRC passed: `True`)
- **Archive Size**: 2,745,530,246 bytes (2.56 GiB)
- **Uncompressed Size**: 3,519,098,173 bytes (3.28 GiB)
- **Total File Entries**: 17,740
- **Extracted**: `True` -> `C:\Users\Tanish Chandra Pilly\.gemini\antigravity\scratch\TRUEPIXEL\datasets\CASIA2`
- **Original Archive Preserved**: Yes (never deleted or modified)
- **Path-Traversal Entries Blocked**: 0

### Image Audit

| Subset | Valid Images | Corrupt | Non-image Files | Width (min/med/max) | Height (min/med/max) |
| --- | ---: | ---: | --- | --- | --- |
| Authentic (`Au`) | 7,491 | 0 | `['Thumbs.db']` | [160, 384, 900] | [160, 256, 901] |
| Tampered (`Tp`) | 5,123 | 0 | `['_list.txt', 'Thumbs.db']` | [160, 384, 900] | [160, 256, 901] |
| Ground-Truth Masks | 5,123 | 0 | `[]` | [160, 384, 900] | [160, 256, 901] |

- **Tampered images with matching GT mask**: 4,981
- **Tampered images without matching GT mask**: 142
- **Tampered subtype breakdown (by filename prefix)**: `{'splicing_Tp_D': 1849, 'copy_move_Tp_S': 3274}`
- **Class balance**: `{'authentic_ratio': 0.5939, 'tampered_ratio': 0.4061}`

## 2. GenImage (`imagenet_glide` — AI-Generated Image Detection)

- **Segment Path**: `C:\Users\Tanish Chandra Pilly\Downloads\imagenet_glide-009.z01`
- **Format**: Spanned/Multipart ZIP Segment (.z01)
- **Segment Size**: 3,221,225,472 bytes (3.00 GiB)
- **Magic Bytes**: `504b0708504b0304`
- **Companion Segments Found**: `[]`
- **Final `.zip` Central Directory Present**: `False`
- **EOCD (`PK\x05\x06`) in Tail**: `False`
- **Archive Complete**: `False`
- **Status**: `incomplete_multipart_archive`
- **Extracted**: `False` (skipped to protect integrity)
- **Notes**: Found only segment 1 (.z01, exactly 3.00 GiB) with PK\x07\x08 spanned signature and no End-of-Central-Directory record. Companion segments (.z02, ..., .zip) are missing. Preserved original file untouched; extraction skipped.
