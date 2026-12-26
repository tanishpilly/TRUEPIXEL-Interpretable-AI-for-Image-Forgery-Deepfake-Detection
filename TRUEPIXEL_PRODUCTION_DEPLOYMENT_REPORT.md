# TRUEPIXEL — Complete Production Deployment Report

**Date:** 2026-12-26  
**Status:** **LIVE & VERIFIED END-TO-END** (Vercel Frontend + Railway Docker ML Backend + Persistent Volume + All 3 Real Models Loaded + Full Production E2E Suite Passed)

---

## 1. Live Production URLs & Identifiers

| Component | Platform | URL / Identifier | Verified Status |
| --- | --- | --- | --- |
| **Frontend (Public Production)** | **Vercel** (`prj_M4IdcSPHiudwkU6e2Tr3GAituPcc`, team `code-black1`, `iad1`) | **https://truepixel-seven.vercel.app** | **READY (`dpl_2qcVdM1o1fMGSnCJFn5491gpqqJT`)**, bundle `index-BekjvTLp.js` verified containing Railway backend URL |
| **Frontend (Team Alias)** | Vercel | https://truepixel-code-black1.vercel.app | Aliased |
| **Backend (FastAPI + PyTorch)** | **Railway** (project `e6f447b3-2e2c-429f-b08b-92f0acfca86e`, service `42249aba-3ce3-426b-a6fe-55d3a71a5213`, `iad`) | **https://truepixel-backend-production.up.railway.app** | **SUCCESS (`95ae495b-436a-4e2e-abf6-7f4a766d3a3f`)**, `HTTP 200 OK`, Uvicorn on `0.0.0.0:8080` |
| **Persistent Storage** | Railway Volume (`truepixel-runtime-data`, `b086a118-a5a0-4fea-998e-525240a73e34`) | Mounted at `/data` (`500 MB`, `iad`) | Verified (`GET /api/history`, `/media/...`, PDF export) |
| **GitHub Repository** | GitHub (`main`) | https://github.com/tanishpilly/TRUEPIXEL-Interpretable-AI-for-Image-Forgery-Deepfake-Detection | Deployed from commit `4e81c311c50f97f9fe7e1afbed691712490fe1d8` |

---

## 2. Deployment Architecture

```text
Browser Client
  └── https://truepixel-seven.vercel.app (Vercel Static React + Vite SPA, iad1)
        │  VITE_API_BASE_URL=https://truepixel-backend-production.up.railway.app
        │  CORS: access-control-allow-origin: https://truepixel-seven.vercel.app
        ▼
https://truepixel-backend-production.up.railway.app (Railway Docker, iad)
  ├── FastAPI + Uvicorn (0.0.0.0:8080, CPU PyTorch)
  ├── CommFor-384 (ViT-S/16 @ 384x384, CVPR 2025, MIT — Primary High-Res AI Detector)
  ├── CASIA V2 (EfficientNet-B0 @ 224x224 — Separate Manipulation Detector)
  ├── CIFAKE (CifakeResNet32 @ 32x32 — Native Low-Res AI Reference Detector)
  ├── PixelDNA (6 checks), Grad-CAM, Cross-Exam, Counterfactual, Evidence Fusion, ReportLab PDF
  └── Persistent Volume (/data/runtime: truepixel.db SQLite + uploads/ + reports/)
      + Static Demo Samples (/app/runtime/samples -> /media/samples)
```

> **Why hybrid Vercel + Railway?**  
> Vercel Python Functions cap request/response bodies at `4.5 MB` (TRUEPIXEL supports `15 MB` uploads and serves `7+ MB` PDF dossiers), fix Hobby memory at `2 GB / 1 vCPU`, and use ephemeral filesystems. Running the Docker ML backend on Railway removes all three constraints while keeping Vercel's global CDN for the React/Vite frontend.

---

## 3. Environment Variables Configured

### Vercel (`truepixel`, `production` & `preview`)
| Variable | Value |
| --- | --- |
| `VITE_API_BASE_URL` | `https://truepixel-backend-production.up.railway.app` |

### Railway (`truepixel-backend`, `production`)
| Variable | Value |
| --- | --- |
| `TRUEPIXEL_RUNTIME_DIR` | `/data/runtime` |
| `TRUEPIXEL_SAMPLES_DIR` | `/app/runtime/samples` |
| `CORS_ORIGINS` | `https://truepixel-seven.vercel.app,https://truepixel-code-black1.vercel.app,https://truepixel-git-main-code-black1.vercel.app,http://127.0.0.1:5173` |

*(No secrets, passwords, or API tokens committed to Git or exposed to the frontend.)*

---

## 4. Production Model Loading Status (`GET /api/models/status`)

| Detector | Loaded | Model Version | Error |
| --- | :---: | --- | --- |
| **`commfor_ai_detector`** (Primary High-Res AI) | **`true`** | `commfor-vit-s16-384-cvpr2025-platt-v1` | `null` |
| **`forgery_detector`** (Separate Manipulation) | **`true`** | `casia2-efficientnet_b0-grouped-v2-20261226` | `null` |
| **`ai_generated_detector`** (Low-Res `32×32` AI) | **`true`** | `cifake-resnet32-v1-20261226` | `null` |

Zero model weights, calibration parameters, classification thresholds, preprocessing, or Evidence Fusion rules were altered.

---

## 5. Live Production End-to-End Verification Results

Executed via [scripts/verify_production_e2e.py](scripts/verify_production_e2e.py) directly against `https://truepixel-backend-production.up.railway.app` with `Origin: https://truepixel-seven.vercel.app` (saved in [reports/production_e2e_results.json](reports/production_e2e_results.json)):

| Check | Result | Verified Output |
| --- | :---: | --- |
| **Vercel Frontend Bundle** | **PASS** | `https://truepixel-seven.vercel.app/assets/index-BekjvTLp.js` contains `truepixel-backend-production.up.railway.app` |
| **`GET /api/health` + CORS** | **PASS** | `HTTP 200 OK`, `access-control-allow-origin: https://truepixel-seven.vercel.app`, all 3 models loaded |
| **`GET /api/models/status`** | **PASS** | All 3 detectors `loaded: true`, `error: null` |
| **`GET /api/samples` + `/media/samples/...`** | **PASS** | `10` samples, sample JPEG served `HTTP 200` (`image/*`) |
| **Real Photo (`A_casia_authentic.jpg`)** | **PASS** | **`REAL IMAGE`** — `CommFor-384` `0.3202` (raw `0.0057`), `CASIA = authentic (0.1031)` |
| **AI-Generated Hi-Res (`test1.png`)** | **PASS** | **`AI-GENERATED IMAGE`** — `CommFor-384` `0.8375` (raw `0.4175`), `CASIA = borderline (0.417)` |
| **AI-Generated `32×32` (`E_cifake_fake.jpg`)** | **PASS** | **`AI-GENERATED IMAGE`** — `CIFAKE` `0.9983` (raw `0.9980`), `CASIA = out_of_domain` |
| **Manipulated Real (`B_casia_splicing.png`)** | **PASS** | **`REAL IMAGE`** (`CommFor-384` `0.2728`, raw `0.0036`) + **separate `CASIA = tampered (0.8676)`** |
| **Inconclusive (`dbms_poster.jpeg`)** | **PASS** | **`INCONCLUSIVE`** — `CommFor-384` `0.6169` (raw `0.0640`), `CASIA = borderline (0.6268)` |
| **`GET /media/uploads/...`** | **PASS** | `HTTP 200 OK` (uploaded preview served from persistent `/data/runtime`) |
| **Invalid Upload Guard** | **PASS** | `HTTP 400` (`Invalid or corrupted image file`) |
| **`GET /api/history`** | **PASS** | `5` persisted investigations read back from `/data/runtime/truepixel.db` |
| **PDF Export & Download** | **PASS** | **`7,251,318` bytes** valid `%PDF` |
| **Cleanup** | **PASS** | All `5` temporary production test rows deleted cleanly via `DELETE /api/history/{id}` |

---

## 6. Remaining Limitations & Operational Notes

1. **Cold start / first container boot:** Loading PyTorch CPU + 3 models takes ~60–80 seconds during container startup (verified once Uvicorn logs `Application startup complete`, all subsequent requests stay warm).
2. **Railway volume size:** Attached volume defaults to `500 MB` on the current plan; grow it in Railway dashboard if you plan to accumulate hundreds of high-resolution uploads and PDFs (or switch `DATABASE_URL` to managed PostgreSQL if scaling across multiple replicas).
3. **Model limitations (unchanged):** `CommFor-384` is not a universal AI detector (harder misses remain on `Imagen3`, `CommunityAI`, and heavily compressed `SocialRF`; heavy JPEG re-encoding lowers raw logits while keeping AUC `0.964–0.986`). Digital posters and heavily compressed messaging images may legitimately return `INCONCLUSIVE`.
4. **No browser click-through executed inside this tool session:** Full live HTTPS API, CORS, bundle-embedded URL, and PDF download verification succeeded; please open **https://truepixel-seven.vercel.app** in your browser (hard refresh `Ctrl+Shift+R`) to visually confirm `CF384 LIVE | CASIA LIVE` and try uploading an image directly.
5. **No further authentication or manual approval is required** — the complete TRUEPIXEL stack is live and operational right now!
