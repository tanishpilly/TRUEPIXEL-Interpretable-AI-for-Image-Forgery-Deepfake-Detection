# TRUEPIXEL — Production Deployment Report

**Date:** 2026-12-26  
**GitHub Repository:** https://github.com/tanishpilly/TRUEPIXEL-Interpretable-AI-for-Image-Forgery-Deepfake-Detection  
**Git Branch & Commit Hash:** `main` @ `8ea577adf702571413be5be8c7e750ee2ae888ea`  
**Commit Message:** `"Deploy TRUEPIXEL forensic image detection platform"`

---

## 1. Live Deployment URLs

| Component | Platform | URL / Status | Verified |
| --- | --- | --- | --- |
| **Frontend (Production)** | **Vercel** (`prj_M4IdcSPHiudwkU6e2Tr3GAituPcc`, team `code-black1`) | **https://truepixel-seven.vercel.app** | **YES — `HTTP/1.1 200 OK`**, serves `index-B9iWAWXp.js` & `index-BE2S13sW.css` |
| **Frontend (Deployment URL)** | Vercel (`dpl_J6ZnGCzZpbZLGtsigFCcUZgDxRVH`) | https://truepixel-3plznusph-code-black1.vercel.app | **READY** (`23s` build, `aliasError: null`) |
| **Frontend (Git Branch Alias)** | Vercel | https://truepixel-code-black1.vercel.app | Aliased |
| **ML Backend (FastAPI + PyTorch)** | **Docker Blueprint ready (`render.yaml` + `Dockerfile`)** | **PENDING USER AUTH on Render / Railway / HF Spaces** | Not yet deployed externally (see Blockers below) |

---

## 2. Why Backend Is Separated from Vercel Functions

Verified directly against Vercel's platform runtime limits (`vercel-functions` specification):

| Constraint | Vercel Python Functions | TRUEPIXEL ML Backend Requirement | Verdict |
| --- | --- | --- | --- |
| **Request/Response Body Cap** | **`4.5 MB`** | Accepts image uploads up to **`15 MB`** + serves images/PDFs (`1.7+ MB`) | **Incompatible** |
| **Bundle / Image Size** | `500 MB` unzipped (standard Python) | PyTorch CPU + torchvision + timm + OpenCV + SciPy + scikit-learn + `102.7 MB` active models (`~1.5+ GB`) | **Exceeds standard limit** |
| **Memory** | Fixed on Hobby plan | 3 loaded deep-learning models resident in RAM (`CommFor-384` ViT-S/16 + `CASIA V2` EfficientNet-B0 + `CIFAKE` ResNet32) | **Needs persistent container RAM** |
| **Filesystem Persistence** | Ephemeral / read-only outside `/tmp` | Needs durable storage for `uploads/`, Grad-CAM/PixelDNA overlays, PDF reports, and SQLite DB (unless Postgres/Blob added) | **Needs persistent disk or managed DB** |

Therefore, TRUEPIXEL uses the recommended hybrid production architecture: **Vercel static hosting (React + Vite SPA)** + **persistent Docker container host (FastAPI + PyTorch CPU + mounted disk / optional PostgreSQL)**.

---

## 3. Repository Contents & Model Hygiene

- **Total committed files:** **`172`** (`33,466` insertions) — **zero** secrets, `node_modules`, `.env`, SQLite `.db`, `datasets/` (`3.46 GB`), `backups/`, `runtime/uploads/`, `runtime/temp/`, `runtime/reports/`, or incomplete `imagenet_glide-009.z01`.
- **Active models committed directly** (all under GitHub's `100 MB` per-file hard limit — no LFS pointer issues during Docker builds):
  - `candidate_models/commfor-model-384/model.safetensors` (`83.22 MB`) *(GitHub printed a >50 MB advisory warning; push succeeded cleanly)*
  - `trained_models/casia_forgery_grouped_v2.pt` (`15.57 MB`)
  - `trained_models/cifake_aigen_best.pt` (`3.89 MB`)
- **Duplicate / archived local checkpoints excluded from Git** (preserved untouched on disk): `casia_forgery_best.pt`, `casia_v2_efficientnet_b0_best.pt`, `casia_v2_resnet18_best.pt`.
- **Local static demo samples included:** `runtime/samples/` (`14` small files + `manifest.json`) so demo samples work immediately in production.

---

## 4. Files Added / Modified for Deployment

### Added
- `.gitignore`, `.dockerignore`, `.env.example`, `frontend/.env.example`
- `Dockerfile` (`python:3.11-slim` + CPU-only PyTorch wheel index + `requirements-prod.txt` + active models + healthcheck)
- `requirements-prod.txt` (`opencv-python-headless`, `psycopg2-binary`, `safetensors`)
- `render.yaml` (Render Blueprint: Docker web service + 2 GB persistent disk at `/var/data`)
- `vercel.json` (`framework: "vite"`, `installCommand: "cd frontend && npm ci"`, `buildCommand: "cd frontend && npm run build"`, `outputDirectory: "frontend/dist"`, SPA rewrite)
- `frontend/src/vite-env.d.ts` (TypeScript typing for `VITE_API_BASE_URL`)

### Modified (Zero ML Weight / Calibration / Threshold / Fusion Logic Changes)
- `backend/config.py` — env-driven `TRUEPIXEL_RUNTIME_DIR`, `TRUEPIXEL_SAMPLES_DIR`, `TRUEPIXEL_DB_PATH`, `CORS_ORIGINS`; removed hardcoded Windows user paths from defaults.
- `backend/database/db.py` — supports `DATABASE_URL` (PostgreSQL, normalizing `postgres://` → `postgresql://`) with seamless SQLite fallback locally.
- `backend/main.py` — env-driven CORS (`allow_credentials=False` when wildcard), added `GET /` status endpoint, mounted `/media/samples` before `/media` so samples serve even with an external disk mounted.
- `frontend/src/services/api.ts` — centralized `API_BASE = import.meta.env.VITE_API_BASE_URL` + `resolveApiUrl()` hydrating all `image_url`, `thumbnail_url`, `heatmap_url`, `overlay_url`, `gt_mask_url`, `manipulated_url`, and `download_url` fields.
- `README.md` — full project introduction, Mermaid architecture diagram, models, datasets, env vars, API reference, local setup, and limitations.

---

## 5. Environment Variables Reference

### Vercel (`truepixel`)
| Name | Value |
| --- | --- |
| `VITE_API_BASE_URL` | `https://<your-deployed-backend-url>` *(no trailing slash — set once backend is live, then redeploy Vercel)* |

### Render (`truepixel-backend`, via `render.yaml`)
| Name | Value |
| --- | --- |
| `PORT` | `8000` |
| `TRUEPIXEL_RUNTIME_DIR` | `/var/data/runtime` |
| `TRUEPIXEL_SAMPLES_DIR` | `/app/runtime/samples` |
| `CORS_ORIGINS` | `https://truepixel-seven.vercel.app,https://truepixel-code-black1.vercel.app,http://127.0.0.1:5173` |
| `DATABASE_URL` | *(optional — leave blank to use SQLite on `/var/data/runtime/truepixel.db`, or paste managed PostgreSQL URL)* |

---

## 6. Verification Results

| Check | Result |
| --- | --- |
| `backend/tests/test_truepixel.py` | **PASS** (5/5) |
| `backend/tests/test_cifake_integration.py` | **PASS** (4/4) |
| `backend/tests/test_commfor_integration.py` | **PASS** (4/4) |
| Local `frontend` `tsc && vite build` | **PASS** (`0` errors) |
| Secret scan across `backend/` & `frontend/src/` | **PASS** (`0` secrets found) |
| Git commit & push to `origin/main` | **PASS** (`8ea577adf702571413be5be8c7e750ee2ae888ea`, `172` files) |
| Vercel deployment (`dpl_J6ZnGCzZpbZLGtsigFCcUZgDxRVH`) | **READY** (`https://truepixel-seven.vercel.app`, `HTTP 200 OK`) |
| Live production **backend** inference checks (genuine, AI, manipulated, inconclusive, history, PDF) | **PENDING** — awaiting external Docker backend deployment (Render / Railway / HF Spaces) |

---

## 7. Remaining Blockers & Exact 3-Step Completion

**Blocker:** No persistent Python/Docker hosting CLI (`render`, `railway`, `flyctl`) or MCP server is authenticated in this environment, so I cannot create the external backend service on your behalf without your login.

To make **https://truepixel-seven.vercel.app** run live cloud inference (~5 minutes):

1. **Deploy the backend on Render:** Go to https://dashboard.render.com → **New → Blueprint** → connect `tanishpilly/TRUEPIXEL-Interpretable-AI-for-Image-Forgery-Deepfake-Detection` (it auto-detects `render.yaml` & `Dockerfile`). Set:
   - `CORS_ORIGINS` = `https://truepixel-seven.vercel.app,https://truepixel-code-black1.vercel.app`
   - `DATABASE_URL` = *(optional PostgreSQL URL, or leave blank for persistent SQLite on the 2 GB disk)*
2. **Link Vercel to the backend:** In Vercel project **`truepixel`** → **Settings → Environment Variables**, add:
   - `VITE_API_BASE_URL` = `https://<your-render-service>.onrender.com`
   Then trigger a **Redeploy** so Vite bakes the URL into the production bundle.
3. **Verify live end-to-end:** Open `https://truepixel-seven.vercel.app`, verify `CF384 LIVE | CASIA LIVE` in the sidebar, scan a genuine photo (`REAL IMAGE`), AI image (`AI-GENERATED IMAGE`), spliced photo (`REAL IMAGE` + `CASIA` manipulation), and export a PDF report.

*(Optional alternative: Hugging Face Spaces Docker SDK or Railway can deploy the exact same `Dockerfile` with zero code changes.)*
