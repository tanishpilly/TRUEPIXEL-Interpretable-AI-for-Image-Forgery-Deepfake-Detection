# TRUEPIXEL
### Don't Just Detect. Investigate. Verify. Explain.

TRUEPIXEL is an interpretable, multi-source digital image forensics workstation that distinguishes **real photographs** from **AI-generated images** while independently investigating **post-hoc image manipulation** (splicing & copy-move).

Instead of returning an unexplained fake/real percentage, TRUEPIXEL provides an inline forensic scanner, **PixelDNA** (6 signal/structural checks), **Forensic X-Ray**, **Cross-Examination Lab**, **Evidence DNA Graph**, **Counterfactual Investigation**, **Manipulation Sandbox**, **Evidence Fusion**, **Uncertainty Shield**, **Trust Passport** (SHA-256), and 14-section **PDF Investigation Reports**.

---

## Features

- **Inline Image Scanner** — Large uncropped preview with forensic reticles, file metadata, animated scanning beam, 5-stage processing rail, and immediate verdict (`REAL IMAGE` / `AI-GENERATED IMAGE` / `INCONCLUSIVE`).
- **Independent 3-Detector Pipeline** — Primary high-resolution AI detection (**CommFor-384**), native low-resolution AI reference (**CIFAKE ResNet32**), and separate manipulation detection (**CASIA V2 EfficientNet-B0**).
- **PixelDNA (6 Checks)** — Noise consistency, Error Level Analysis (ELA), EXIF/provenance metadata, edge coherence, ORB copy-move clustering, and SHA-256 integrity.
- **Forensic X-Ray** — Original vs. Grad-CAM attention vs. experimental anomaly maps with opacity controls (explicitly labeled as attention maps, never pixel-level proof).
- **Cross-Examination Lab** — Controlled JPEG, resize, blur, and crop stress tests to measure prediction stability.
- **Evidence DNA Graph & Counterfactual Investigation** — Live traceable evidence graph (anti-double-counting) and region-masking perturbation probes.
- **Manipulation Sandbox, Uncertainty Shield, Trust Passport & PDF Reports** — Educational live editing demos, abstention handling, SHA-256 provenance identity, and exportable ReportLab PDF dossiers.

---

## Technology Stack

- **Frontend:** React 18, Vite 6, TypeScript, Tailwind CSS, Framer Motion, Recharts, Lucide Icons
- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic, SQLAlchemy
- **ML & Vision:** PyTorch, Torchvision, TIMM, Safetensors, OpenCV, Pillow, NumPy, SciPy, Scikit-learn
- **Reporting & Storage:** ReportLab (PDF), SQLite locally / PostgreSQL via `DATABASE_URL` in production

---

## Production Architecture

```mermaid
flowchart LR
    U["Browser Client"] --> V["Vercel Static Hosting (React + Vite SPA)"]
    V -->|"VITE_API_BASE_URL + CORS"| B["Persistent Python Docker Host (FastAPI + Uvicorn)"]
    B --> M1["CommFor-384 (ViT-S/16, 83.2 MB)"]
    B --> M2["CASIA V2 (EfficientNet-B0, 15.6 MB)"]
    B --> M3["CIFAKE (ResNet32, 3.9 MB)"]
    B --> DB["PostgreSQL (DATABASE_URL) or Persistent SQLite"]
    B --> FS["Persistent Disk (TRUEPIXEL_RUNTIME_DIR: uploads, heatmaps, PDFs)"]
```

> **Why is the ML backend hosted separately from Vercel Functions?**  
> Vercel's standard Python Functions enforce a 500 MB bundle limit, a **4.5 MB request/response body cap** (TRUEPIXEL accepts up to 15 MB uploads), fixed memory on Hobby, and an ephemeral filesystem. Deploying the React/Vite frontend on **Vercel** and the FastAPI+PyTorch backend on a **persistent Docker host** (e.g., Render via `render.yaml`) preserves full upload sizes, model residency, durable storage, and PDF exports reliably.

---

## Models

| Detector | Role | Architecture | Input Preprocessing | Key Benchmark |
| --- | --- | --- | --- | --- |
| **`CommFor-384`** (`OwensLab/commfor-model-384`, MIT, CVPR 2025) | **Primary High-Res AI Detector** (`min(w,h) ≥ 128 px`) | ViT-S/16 (`83.22 MB`) | EXIF-transpose RGB → `Resize(440, BILINEAR)` → `CenterCrop(384)` → ImageNet norm → `sigmoid` → val-Platt (`a=0.4952, b=1.8049`) | `AIGIBench` test `n=98`: AUC **`0.9675`**, Val-Platt Acc **`0.9286`**, F1 **`0.9263`** (3-zone: `≤0.35` Real / `0.35–0.65` Inconclusive / `≥0.65` AI) |
| **`CASIA V2`** | **Separate Manipulation Detector** (never merged with AI-gen) | EfficientNet-B0 (`15.57 MB`) | RGB → `224×224` → val temp scaling `T=1.4713` | Zero-leakage grouped test `n=1,863`: Acc **`0.7150`**, F1 **`0.6849`**, AUC **`0.7859`** (`Tp_D` rec `0.730`, `Tp_S` rec `0.804`) |
| **`CIFAKE`** | **Low-Res / Secondary AI Reference** (`max(w,h) ≤ 64 px`) | `CifakeResNet32` (`3.89 MB`) | RGB → `32×32` → val temp scaling `T=0.9790` | Official test `n=20,000`: Acc **`0.9435`**, F1 **`0.9438`**, AUC **`0.9867`** |

---

## Datasets

- **CASIA 2.0** — 7,491 Authentic (`Au`), 5,123 Tampered (`Tp`: 1,849 splicing `Tp_D`, 3,274 copy-move `Tp_S`), 4,981 exact matching ground-truth masks. Re-split using strict zero-leakage source-ID grouping (`reports/casia_grouped_split.json`).
- **CIFAKE** — 100,000 train / 20,000 official test (`32×32` CIFAR-10 real vs. Stable Diffusion v1.4).
- **HorizonTEL/AIGIBench** — Strictly held-out cross-benchmark test & disjoint validation slices (`98` test + `98` val across `FLUX1-dev`, `SD3`, `Midjourney`, `DALLE-3`, `Imagen3`, `CommunityAI`, `SocialRF`).
- **GenImage (`imagenet_glide-009.z01`)** — Incomplete multipart archive kept untouched locally; never extracted or fabricated.

---

## Local Setup

### Backend
```bash
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173** (Vite proxies `/api` and `/media` to `http://127.0.0.1:8000`).  
On Windows, you can also run `./start_truepixel.ps1`.

### Tests & Production Build
```bash
python backend/tests/test_truepixel.py
python backend/tests/test_cifake_integration.py
python backend/tests/test_commfor_integration.py
cd frontend && npm run build
```

---

## Environment Variables

### Frontend (`frontend/.env.example`)
| Variable | Purpose |
| --- | --- |
| `VITE_API_BASE_URL` | Deployed FastAPI backend URL (no trailing slash). Leave empty locally to use the Vite proxy. |

### Backend (`.env.example`)
| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | Server bind port |
| `CORS_ORIGINS` | `*` | Comma-separated allowed frontend origins (set to your Vercel URL in production) |
| `DATABASE_URL` | SQLite (`runtime/truepixel.db`) | Optional managed PostgreSQL URL (`postgresql://...`) |
| `TRUEPIXEL_RUNTIME_DIR` | `./runtime` | Persistent directory for uploaded images, heatmaps, PDFs, and SQLite DB |
| `TRUEPIXEL_SAMPLES_DIR` | `./runtime/samples` | Static directory for held-out demo samples |

---

## Key API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` & `/api/health` | Service status, loaded models, investigation count |
| `GET` | `/api/models/status` | Independent status for CommFor-384, CASIA V2, and CIFAKE |
| `GET` | `/api/datasets/status` | Verified dataset audits & demo samples |
| `POST` | `/api/analyze` | Full investigation (3 detectors + 6 PixelDNA checks + fusion + DB persist) |
| `POST` | `/api/analyze/sample` | Run full investigation on a held-out verification sample |
| `POST` | `/api/analyze/forgery` | Stateless CASIA V2 manipulation check |
| `POST` | `/api/analyze/ai-generated` | Stateless AI check (`?model=auto\|commfor\|cifake`) |
| `POST` | `/api/forensics/analyze` | Stateless PixelDNA 6-test suite |
| `POST` | `/api/cross-examination/run` | 9-perturbation stability test |
| `POST` | `/api/counterfactual/analyze` | Region-masking perturbation experiment |
| `POST` | `/api/sandbox/manipulate` | Interactive copy-move / remove / compress demo |
| `GET` | `/api/history` / `/api/history/{id}` | List or retrieve persisted investigations |
| `DELETE` | `/api/history/{id}` | Delete an investigation record |
| `POST` | `/api/report/{id}/export?format=pdf\|json` | Generate PDF or JSON forensic dossier |
| `GET` | `/api/report/{id}/download?format=pdf\|json` | Download generated forensic dossier |

---

## Known Limitations

- **Not a universal AI-generated image detector:** Harder misses still occur on unseen/heavily compressed generators (`Imagen3`, `CommunityAI`, `SocialRF`).
- **JPEG compression effect:** Heavy JPEG re-encoding shifts raw `CommFor-384` logits negative, reducing AI recall even while ROC-AUC stays `0.964–0.986` (`FPR = 0.0%`).
- **Center-crop coverage:** `CenterCrop(384)` after `Resize(440)` inspects the central region and omits outer margins on tall/wide screenshots.
- **Digital posters / graphics:** Non-photographic posters and heavily compressed messaging images may legitimately return `INCONCLUSIVE`.
- **Grad-CAM is attention, not localization:** Attention maps never substitute for pixel-level ground-truth segmentation masks.
