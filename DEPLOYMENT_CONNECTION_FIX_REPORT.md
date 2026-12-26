# TRUEPIXEL — Production Backend Connection Fix Report

**Date:** 2026-12-26  
**Production Frontend URL:** https://truepixel-seven.vercel.app  
**GitHub Repository:** https://github.com/tanishpilly/TRUEPIXEL-Interpretable-AI-for-Image-Forgery-Deepfake-Detection  
**Git Commit Hash (fix):** `44fdbc60787c32dbd4fb26938282885bf337d33d`  
**Status:** **PARTIAL — Frontend error-handling & routing bug FIXED and redeployed; Live cloud ML backend NOT yet deployed (external hosting login required).**

---

## 1. Exact Root Cause (Verified Live)

The error `Unexpected token '<', "<!doctype "... is not valid JSON` happened because of **three compounding facts**:

1. **No backend deployed yet & `VITE_API_BASE_URL` unset on Vercel:**
   - Verified via Vercel API (`filter_project_envs` on `prj_M4IdcSPHiudwkU6e2Tr3GAituPcc`): **`envs: []`, `hiddenProductionEnvCount: 0`**.
   - Therefore `API_BASE` in `frontend/src/services/api.ts` resolved to `""` (empty string) in production.
2. **Requests hit the Vercel SPA fallback rewrite:**
   - `GET https://truepixel-seven.vercel.app/api/health` returned:
     ```http
     HTTP/1.1 200 OK
     Content-Disposition: inline; filename="index.html"
     Content-Type: text/html; charset=utf-8
     ```
     because `vercel.json` rewrote **all** paths except `assets/` and `favicon.ico` to `/index.html`.
3. **Unchecked `res.json()` parsing:**
   - `handleJson()` called `res.json()` without checking `content-type`, throwing the raw `SyntaxError` on `<!doctype html>`.

*(Zero hardcoded `localhost` or `127.0.0.1` URLs exist in `frontend/src/` — confirmed by repo-wide scan; 100% of API requests go through `frontend/src/services/api.ts`.)*

---

## 2. Backend Hosting Evaluation & Current Status

- **Backend hosting platform chosen:** Persistent Docker host (**Render** Blueprint via committed `render.yaml` + `Dockerfile`, or Railway / Hugging Face Spaces Docker).
- **Why NOT Vercel Python Functions:**
  - Request/response body cap is **`4.5 MB`** (TRUEPIXEL accepts `15 MB` image uploads and serves `1.7+ MB` PDFs).
  - Standard Python bundle cap is **`500 MB`** (PyTorch CPU + torchvision + timm + OpenCV + SciPy + scikit-learn + `102.7 MB` active models ≈ `1.5+ GB`).
  - Hobby plan has fixed memory and an ephemeral filesystem (incompatible with local SQLite, uploaded originals, heatmaps, and PDFs without external storage).
- **Actual backend URL:** **NOT DEPLOYED YET (BLOCKED on user login).**
  - Checked this environment for authenticated backend hosts:
    - `render`, `railway`, `flyctl` CLIs: **not installed / no auth env vars**.
    - `hf auth whoami`: **`Error: Not logged in`**.
    - No Render / Railway / HF MCP server is connected.
  - Per strict rules, **no placeholder URL or fake/mock backend was deployed.**

---

## 3. Fixes Implemented & Deployed

1. **`vercel.json`:** Excluded `/api/` and `/media/` from the SPA `index.html` rewrite (`"/((?!assets/|api/|media/|favicon.ico).*)"`) so unrouted API calls return HTTP `404` instead of masquerading as `200 OK` HTML.
2. **`frontend/src/services/api.ts`:**
   - Checks `content-type` header (`application/json` / `+json`) **before** calling `res.json()`.
   - Detects `IS_BACKEND_UNCONFIGURED_PROD` (`!import.meta.env.DEV && !API_BASE`).
   - Returns clear, human-readable error messages instead of raw HTML parser errors.
   - Wraps `res.json()` in `try/catch` to handle malformed JSON cleanly.
3. **`frontend/src/App.tsx`:** Skips issuing 4 doomed requests on mount when `IS_BACKEND_UNCONFIGURED_PROD` is true and shows one clear banner explaining that the backend needs to be deployed and linked via `VITE_API_BASE_URL`.

*(Zero changes made to model weights, calibration parameters, classification thresholds, Evidence Fusion logic, preprocessing, or SQLite records.)*

---

## 4. Vercel Environment Variables & CORS Configuration

| Where | Variable | Current Value | Required Value Once Backend Is Live |
| --- | --- | --- | --- |
| **Vercel (`truepixel`)** | `VITE_API_BASE_URL` | *(unset)* | `https://<actual-backend-url>` (no trailing slash, then **Redeploy**) |
| **Backend (`render.yaml`)** | `CORS_ORIGINS` | Configured via env var | `https://truepixel-seven.vercel.app,https://truepixel-code-black1.vercel.app,http://127.0.0.1:5173` |
| **Backend (`render.yaml`)** | `TRUEPIXEL_RUNTIME_DIR` | `/var/data/runtime` | Persistent disk mount |
| **Backend (`render.yaml`)** | `TRUEPIXEL_SAMPLES_DIR` | `/app/runtime/samples` | Static demo samples inside container |
| **Backend (`render.yaml`)** | `DATABASE_URL` | *(optional)* | PostgreSQL URL or leave blank for SQLite on `/var/data/runtime/truepixel.db` |

---

## 5. Production Test Results (Actual — Honest Status)

| Check | Status | Evidence |
| --- | --- | --- |
| Local `frontend` `tsc && vite build` | **PASS** | `0` TypeScript errors, built in `6.21s` (`index-DBmHOlUb.js`) |
| Repo-wide `fetch`/`axios`/`localhost` scan | **PASS** | All 15 API calls centralized in `frontend/src/services/api.ts`; `0` `localhost` URLs |
| Vercel `/api/health` before fix | **REPRODUCED BUG** | `HTTP 200`, `text/html`, `index.html` |
| Vercel redeployment after fix | **READY (VERIFIED)** | `dpl_EM1bfjEDQjH4apH3xSeRW1JTxR5e` (commit `44fdbc60787c32dbd4fb26938282885bf337d33d`); `/` returns `HTTP 200`, `/api/health` now returns clean `HTTP 404 Not Found` (`text/plain`) instead of `200 OK` `index.html` |
| Production `GET /api/health` (real FastAPI) | **BLOCKED** | Backend not yet deployed externally |
| Production `GET /api/models/status` | **BLOCKED** | Backend not yet deployed externally |
| Production `POST /api/analyze` (real/AI/manipulated/inconclusive) | **BLOCKED** | Backend not yet deployed externally |
| Production `GET /api/history` & PDF export | **BLOCKED** | Backend not yet deployed externally |

---

## 6. Exact Steps to Complete Live End-to-End Deployment

1. **Authenticate & deploy the FastAPI Docker backend** (using the already-pushed `Dockerfile` + `render.yaml` on `main`):
   - **Render (recommended):** https://dashboard.render.com → **New → Blueprint** → select `tanishpilly/TRUEPIXEL-Interpretable-AI-for-Image-Forgery-Deepfake-Detection`.
   - Set `CORS_ORIGINS` = `https://truepixel-seven.vercel.app,https://truepixel-code-black1.vercel.app,http://127.0.0.1:5173`.
   - *(Or deploy the exact same `Dockerfile` on Railway or Hugging Face Spaces Docker.)*
2. **Send me the actual live backend URL** (e.g., `https://truepixel-backend.onrender.com`).
   - Because Vercel MCP **is** authenticated here, I can immediately set `VITE_API_BASE_URL` on Vercel project `truepixel`, trigger a production redeploy, and run ALL live end-to-end tests (`GET /api/health`, `GET /api/models/status`, `POST /api/analyze` for real/AI/manipulated/inconclusive, `GET /api/history`, demo samples, and PDF export)!

*(**Quick alternative for an immediate live demo right now without waiting for Render:** If you run `hf auth login` in your terminal or start a Render/Railway backend, paste the live URL back here and I will finish connecting and testing Vercel end-to-end within 2 minutes.)*
