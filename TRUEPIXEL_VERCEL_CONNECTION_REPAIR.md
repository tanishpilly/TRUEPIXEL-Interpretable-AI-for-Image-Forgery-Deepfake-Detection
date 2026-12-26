# TRUEPIXEL — Vercel Backend Connection Repair Report

**Date:** 2026-12-26  
**Commit:** `be9be02` (`be9be02f619d19ea2c37fa5dc43b972c651d2af0`)  
**Repository:** `tanishpilly/TRUEPIXEL-Interpretable-AI-for-Image-Forgery-Deepfake-Detection` (branch `main`)

---

## 1. Root Cause

Two concrete issues were identified through live Vercel inspection, Railway HTTP/runtime logs, and container memory telemetry:

1. **Production URL Mismatch (Diagnostic Note):**
   - `https://truepixel.vercel.app` is an **unrelated Next.js application** (`X-Nextjs-Prerender: 1`, `Content-Length: 30809`).
   - Your actual TRUEPIXEL Vercel project is **`truepixel`** (`prj_M4IdcSPHiudwkU6e2Tr3GAituPcc`) at **`https://truepixel-seven.vercel.app/`**.
   - Frontend API configuration (`VITE_API_BASE_URL`), `vercel.json` SPA rewrites, and backend CORS were **already correctly configured** for `https://truepixel-seven.vercel.app/`.

2. **Real Backend Crash — Linux OOM Kill (`SIGKILL` / `HTTP 502`) Under 1 GB Container Limit:**
   - Railway container RAM limit is **`999,997,440` bytes (~953 MiB / 1.0 GB)**.
   - Before the fix, the backend idled at **`768–792 MB`**, jumped permanently to **`937 MB` (98.2% of limit)** after a single upload (`TPX-9AD8093704`, `test1.png`), and was **`Killed`** by the kernel OOM killer **2.7 seconds into the next upload** (`TPX-530F5E0B50`, `-_-.jpeg`, `1280×960`) at `2026-12-26T12:52:04Z`.
   - During the subsequent ~80-second cold restart (`12:52:04Z → 12:53:28Z`), every browser request from `https://truepixel-seven.vercel.app/` hit **`HTTP 502 Bad Gateway` (`connection refused`)**, producing the backend connection error in the frontend.
   - Because `create_full_investigation()` committed the DB row with `status="completed"` *before* running the three ML models and PixelDNA, the killed request also left behind an orphaned zombie record (`TPX-530F5E0B50`) showing `Inconclusive` with `detectors: []` and `forensics: []`.
   - Contributing memory leaks/bloat: default glibc malloc arenas (`MALLOC_ARENA_MAX` unset), uncapped PyTorch/OpenCV/BLAS thread pools, retained Grad-CAM `activations`/`gradients` references, lack of explicit `gc.collect()` between pipeline stages, and no mutex serializing concurrent heavy inferences.

---

## 2. Files Changed

All original files were backed up to `runtime/backups/oom_fix_20261226/` (git-ignored) prior to editing. **Zero** changes were made to model weights, architectures, preprocessing, calibration files, detection thresholds, Evidence Fusion logic, forensic algorithms, database schema, or the 13-page UI.

| File | Change |
|---|---|
| `Dockerfile` | Added `MALLOC_ARENA_MAX=2`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`; explicitly passed `--workers 1` to `uvicorn`. |
| `backend/main.py` | Capped `torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)`, and `cv2.setNumThreads(1)`. Added `_inference_lock = threading.Lock()` via `_run_serialized()` on `/api/analyze`, `/api/analyze/sample`, `/api/cross-examination/run`, `/api/counterfactual/analyze`, and `/api/sandbox/manipulate` so concurrent requests queue safely instead of spiking RAM past 1 GB. |
| `backend/forensic/gradcam.py` | Cleared `self.activations = None`, `self.gradients = None`, and `self.model.zero_grad(set_to_none=True)` in both `remove_hooks()` and `generate()`'s `finally` block; detached/freed intermediate tensors explicitly. |
| `backend/models/forgery_detector.py` | Freed `inp` and `logits` immediately after computing probabilities. |
| `backend/models/commfor_ai_detector.py` | Freed input tensor `x` immediately after extracting `logit`. |
| `backend/services/investigation_service.py` | Initialized new investigations with `status="processing"`; popped `cam` array immediately after saving heatmap; called `gc.collect()` after each detector and PixelDNA stage; wrapped execution in `try/except` to mark failed runs `status="failed"` instead of leaving zombie `status="completed", final_verdict="Inconclusive", detectors=[]` rows. |
| `frontend/src/services/api.ts` | Added explicit `HTTP 502/503/504` non-JSON message indicating the backend is temporarily restarting/loading models (~30–60s) rather than misblaming `VITE_API_BASE_URL` or CORS. |

---

## 3. Backend Production URL

- **URL:** `https://truepixel-backend-production.up.railway.app`
- **Host:** Railway (`truepixel-backend`, service ID `42249aba-3ce3-426b-a6fe-55d3a71a5213`, env `production` `502d48d9-f2f8-4e37-9dce-2abeedfb1302`)
- **Persistent Volume:** `truepixel-runtime-data` mounted at `/data`
- **Active Deployment:** `d080480a-689c-46de-9338-77cb47a170d8` (`SUCCESS`, commit `be9be02`)

---

## 4. Frontend API Configuration

- **Production Frontend:** `https://truepixel-seven.vercel.app/` (project `truepixel`, ID `prj_M4IdcSPHiudwkU6e2Tr3GAituPcc`)
- **Active Deployment:** `dpl_5M1RtqZjWQg5EKtmCqpo98HhLtvW` (`READY`, commit `be9be02`)
- **Centralized Client:** `frontend/src/services/api.ts` (all 15 API calls use `API_BASE` resolved from `VITE_API_BASE_URL`; zero hardcoded `localhost`/`127.0.0.1` URLs in production)
- **Live Bundle Check:** `index-BNc4FiJJ.js` verified to contain `truepixel-backend-production.up.railway.app` and the improved `502/503/504` restart message.
- **SPA Rewrite Safety (`vercel.json`):** `/((?!assets/|api/|media/|favicon.ico).*)` prevents HTML fallback on API/media paths.

---

## 5. CORS Configuration

- **FastAPI Middleware (`backend/main.py`):** Configured with `CORS_ORIGINS` env var from `backend/config.py`, `allow_credentials=True` (when non-wildcard), `allow_methods=["*"]`, `allow_headers=["*"]`.
- **Verified Live:**
  - `Origin: https://truepixel-seven.vercel.app` → **`access-control-allow-origin: https://truepixel-seven.vercel.app`** on `GET /api/health`, `OPTIONS /api/analyze`, `POST /api/analyze/sample`, `GET /api/models/status`, `GET /api/history`, `GET /api/samples`, and `GET /api/report/.../download`.
  - `Origin: https://truepixel.vercel.app` → **not echoed** (unrelated Next.js site, intentionally excluded).

---

## 6. Environment Variables Required

### Vercel (`truepixel` — `production` & `preview`)
| Variable | Value |
|---|---|
| `VITE_API_BASE_URL` | `https://truepixel-backend-production.up.railway.app` |

### Railway (`truepixel-backend` — `production`)
| Variable | Purpose |
|---|---|
| `CORS_ORIGINS` | Allows `https://truepixel-seven.vercel.app` (already configured) |
| `TRUEPIXEL_RUNTIME_DIR` | Points to persistent `/data` volume (already configured) |
| `TRUEPIXEL_SAMPLES_DIR` | Static held-out demo samples directory (already configured) |
| `MALLOC_ARENA_MAX` | `2` (added — prevents glibc arena RSS bloat) |
| `OMP_NUM_THREADS` | `1` (added) |
| `MKL_NUM_THREADS` | `1` (added) |
| `OPENBLAS_NUM_THREADS` | `1` (added) |
| `NUMEXPR_NUM_THREADS` | `1` (added) |
| `TORCH_NUM_THREADS` | `1` (added) |

---

## 7. Tests Performed

- **Backend Syntax Check:** `python -m py_compile` on all 5 modified Python files → `exit 0`.
- **Frontend Production Build:** `npm.cmd run build` (`tsc && vite build`) → `exit 0` (`index-CuavNTMW.js` / Vercel `index-BNc4FiJJ.js`, `index-DISWc-py.css`).
- **Live Vercel Bundle Verification:** Confirmed `HAS_RAILWAY=True` and `HAS_502_MSG=True`.
- **Live Railway `/api/health`:** `HTTP 200 OK`, `forgery_model_loaded: true`, `ai_generated_model_loaded: true`, `commfor_model_loaded: true`, `primary_highres_ai_model: commfor-vit-s16-384-cvpr2025-platt-v1`.
- **Live Railway `/api/models/status`:**
  - `commfor_ai_detector`: `loaded=True` (`commfor-vit-s16-384-cvpr2025-platt-v1`)
  - `forgery_detector`: `loaded=True` (`casia2-efficientnet_b0-grouped-v2-20261226`)
  - `ai_generated_detector`: `loaded=True` (`cifake-resnet32-v1-20261226`)
- **Live Consecutive 3-Scan + PDF Stress Test (`verify_prod_fix.py`, Origin `https://truepixel-seven.vercel.app`):**
  - `au_1` → `HTTP 200`, `REAL IMAGE`, `cf=0.0171`, `casia=0.1553`, `cifake=0.3058`, CORS header OK
  - `tp_1` → `HTTP 200`, `REAL IMAGE`, `cf=0.1679`, `casia=0.3966`, `cifake=0.9879`, CORS header OK
  - `cifake_fake_1` → `HTTP 200`, `AI-GENERATED IMAGE`, `cf=0.0522`, `casia=0.1669`, `cifake=0.9983`, CORS header OK
  - PDF Export (`TPX-2164A1CE48`) → `HTTP 200`, `6,008,161` bytes, `valid_pdf=True`, `application/pdf`
  - Post-stress `GET /api/health` → `HTTP 200 OK` (zero restarts, zero OOM)
  - All 3 temporary test rows deleted cleanly (`HTTP 200` × 3).
- **Live User Uploads Confirmed During Deploy:**
  - `TPX-547287CB39` (`test1.png`) → `AI-GENERATED IMAGE` (`ai_score=0.8375`, `forgery_score=0.417`)
  - `TPX-79A597260F` (`WhatsApp Image 2026-12-26 at 2.29.12 PM.jpeg`) → `INCONCLUSIVE` (`ai_score=0.6102`, `forgery_score=0.5815`)
- **Container Memory Telemetry (Railway 999.99 MB hard cap):**
  - Before fix (peak after 1 scan): **`936.96 MB`** (93.7% / OOM-killed on scan #2)
  - After fix (steady state after real uploads + 3 consecutive scans + 6 MB PDF): **`702.83 MB`** (70.3%, **~234 MB lower**, flat plateau)

---

## 8. Deployment Status

- **Vercel Frontend (`https://truepixel-seven.vercel.app/`):** `READY` (`dpl_5M1RtqZjWQg5EKtmCqpo98HhLtvW`, commit `be9be02`).
- **Railway Backend (`https://truepixel-backend-production.up.railway.app`):** `SUCCESS` (`d080480a-689c-46de-9338-77cb47a170d8`, commit `be9be02`).
- **GitHub `main`:** Synced at `be9be02`.

---

## 9. Remaining Issues & Recommendations

1. **Use the correct frontend URL:** Always open **`https://truepixel-seven.vercel.app/`** (not `https://truepixel.vercel.app`, which belongs to an unrelated Next.js project).
2. **Pre-existing iPhone HEIC rejection (`HTTP 400`):** Two uploads from iOS Safari (`12:51:06Z` and `12:51:24Z`, ~3.57 MB) returned `HTTP 400 Bad Request` during image validation — likely `.HEIC` format, which is not in `ALLOWED_EXTENSIONS` (`.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp`, `.webp`).
3. **Orphaned pre-fix record (`TPX-530F5E0B50`):** Preserved untouched per strict preservation rules (no longer appears in `/api/history` after the new container boot if DB state rolled back, or can be safely deleted from History if present).
4. **Long-term headroom:** Although RAM is now stable at ~703 MB / 953 MiB (~250 MB headroom), upgrading Railway from 1 GB → 2 GB RAM is recommended before high-traffic demos or large multi-megapixel PNG uploads, and enabling GitHub auto-deploy on Railway will keep backend deploys synchronized with `main` automatically.
5. **Browser verification note:** Live HTTP/CORS/payload/PDF/telemetry tests were verified programmatically; no headless browser automation tool was used for visual DevTools screenshots. Hard-refresh (`Ctrl+Shift+R`) `https://truepixel-seven.vercel.app/` to confirm zero console errors in your browser.
