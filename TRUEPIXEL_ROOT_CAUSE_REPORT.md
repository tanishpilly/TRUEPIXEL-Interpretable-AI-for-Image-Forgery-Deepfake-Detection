# TRUEPIXEL — Root Cause Report (`TRUEPIXEL_ROOT_CAUSE_REPORT.md`)

**Problem Reported:** Different real user uploads (WhatsApp photos, PNGs, posters) repeatedly returned `Inconclusive` with the same generic explanation.

## Verified Root Causes (Backed by Real DB & Logit Trace)

### 1. [PRIMARY — REAL] Out-of-Domain Inputs Produced Genuinely Near-Zero CASIA Logits
- All 4 real user uploads in `runtime/truepixel.db` had genuine **borderline CASIA V2 probabilities** inside the `0.35–0.65` uncertainty band:
  - `WhatsApp_2.32` (`728×1600`, ratio `2.20:1`): `P(tp) = 0.531`
  - `WhatsApp_2.29` (`900×1600`, ratio `1.78:1`): `P(tp) = 0.582`
  - `test1.png` (`1197×1314`): `P(tp) = 0.417`
  - `dbms_poster` (`1024×1536` graphic poster): `P(tp) = 0.627` (squished from portrait; `center_crop = 0.497`, `pad = 0.449`)
- CASIA 2.0 contains classic `384×256` (`1.5:1` landscape) natural photographs — NOT modern portrait WhatsApp screenshots, graphic posters, or high-res PNGs. So **`Inconclusive` is scientifically honest** for those borderline scores; lowering the threshold to force certainty would fabricate reliability.

### 2. [CODE BUG] Short-Circuited Borderline Explanation in `evidence_fusion.py:223`
```python
elif forg_completed and 0.35 <= forg_score <= 0.65 and (not ai_completed or 0.35 <= ai_score <= 0.65):
```
Whenever `CIFAKE` returned an extreme score (`0.278`, `0.736`, `0.064`, `0.007`), **even when `CIFAKE` was out-of-domain (`>64 px`)**, this condition failed and dumped every upload into the identical generic `else:` string: *"Evidence across detectors and forensic tests was insufficient for a decisive assessment."*

### 3. [CODE BUG] Broken F-String in `evidence_fusion.py:242`
`f"CASIA forgery detector leaned authentic ({forg_score:.3f} if available)..."` emitted literal `"if available"` text instead of a conditional.

### 4. [LOGIC FLAW] Out-of-Domain `CIFAKE` (`>64 px`) & `CASIA` (`≤64 px`) Cross-Polluted Fusion
- On `D_cifake_real.jpg` (native `32×32`), in-domain `CIFAKE` gave **`P(real) = 0.997`**, yet 7×-upscaled out-of-domain `CASIA` (`0.3531`, literally `0.0031` above `0.35`!) forced **`Inconclusive`**.
- On high-res uploads (`>64 px`), downscaled `CIFAKE` (`32×32` discards **99.93%** of a 1.5 MP image) was still allowed into `dual_positive_overlap`, `supporting`/`contradictory` lists, and borderline gating — and shown prominently in cyan without an **`OUT OF DOMAIN`** badge.

### 5. [UX CLARITY] Ambiguous Score Labels & Missing Aspect-Ratio Warnings
- `ImageScannerPage`, `CommandCenterPage`, and `HistoryPage` showed unlabeled percentages (`CASIA Score`, `73.6% (ai_generated)`) instead of explicit `Tampered / Authentic` and `AI-Gen / Real` class probabilities, domain status (`IN DOMAIN`, `ASPECT SHIFT`, `OUT OF DOMAIN`), and PixelDNA residual indicator summary.
