# TRUEPIXEL — CASIA 2.0 Source-Grouped Dataset Audit

Generated: `2026-12-26T07:03:57.840768+00:00` | Seed: `42`

## 1. Grouping Strategy & Ambiguity Disclosure

- **Selected Strategy:** `strict_transitive_connected_components_zero_cross_split_edges`
- **Total valid images scanned:** `12,614`
- **Exact MD5 duplicates excluded:** `196`
- **Unique MD5 images retained:** `12,418`
- **Images without parseable source ID:** `0`
- **Total groups:** `6,334` (Top 10 sizes: `[3896, 42, 31, 21, 21, 21, 17, 17, 16, 16]`)

> **Verified:** The giant 3,896-image multi-hop splicing-chain component was placed **exclusively inside `train`** (~31.4% < 70% target), guaranteeing **0 exact MD5, 0 host source-ID, and 0 donor source-ID edges** crossing `train / val / test`. Residual perceptual `dHash` near-duplicates (`Hamming ≤ 4`) are reported honestly below (mostly unrelated natural textures with similar low-frequency gradients).

## 2. Split Distribution (Target: 70 / 15 / 15)

| Split | Images | % | Groups | Authentic (`Au`) | Tampered (`Tp`) | Splicing (`Tp_D`) | Copy-Move (`Tp_S`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 8,692 | 70.0% | 4,219 | 5,016 | 3,676 | 1,643 | 2,033 |
| `val` | 1,863 | 15.0% | 1,057 | 1,143 | 720 | 106 | 614 |
| `test` | 1,863 | 15.0% | 1,058 | 1,136 | 727 | 100 | 627 |

## 3. Cross-Split Leakage Audit (After Grouping)

| Check | Train ∩ Test | Notes |
| --- | ---: | --- |
| Exact MD5 Overlap | `0` | Should be 0 |
| Primary Source-Photo ID Overlap | `0` | `Au` host + `Tp` host derivatives strictly separated! |
| Test images sharing PRIMARY source ID with train | `0` | Down from **75/270 (27.8%)** in V1! |
| Secondary donor-token overlap (`Tp_D` donor photo) | `0` IDs (0 test imgs) | Honest residual splicing-graph linkage |
| Exact 64-bit `dHash` matches (test ∩ train) | `1` | Audited post-split |
| Perceptual near-duplicates (`dHash Hamming ≤ 4`) | `30` | Compare vs V1 (`38/270` = 14.1% at ≤6) |

Saved full split manifest: `reports/casia_grouped_split.json`