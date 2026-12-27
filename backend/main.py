"""TRUEPIXEL FastAPI Backend Application."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

# Prevent OpenCV 5.x from loading ~139 MB GPU OpenCL runtime DLL on CPU-only hosts
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")
import cv2
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.config import (
    AIGEN_METRICS_PATH,
    ALLOWED_VIDEO_EXTENSIONS,
    APP_VERSION,
    CASIA_ARCHIVE_DEFAULT,
    CIFAKE_INSPECTION_PATH,
    CORS_ORIGINS,
    DATASET_REPORT_PATH,
    ENABLE_ONNX_SUBPROCESS_V2,
    ENABLE_V2_LAZY_MODELS,
    GENERATED_REPORTS_DIR,
    MAX_ACTIVE_V2_MODELS,
    MEDIA_RETENTION_DAYS,
    MULTIMODAL_DIR,
    GENIMAGE_SEGMENT_DEFAULT,
    LOCALIZATION_METRICS_PATH,
    PROJECT_ROOT,
    RUNTIME_DIR,
    SAMPLES_DIR,
    TEMP_DIR,
    UPLOADS_DIR,
    USE_ONNX_V1,
    V2_MAX_VIDEO_BYTES,
    V2_MIN_TEMP_FREE_MB,
)
from backend.database.db import get_db, init_db
from backend.database.models import Investigation, MultimodalInvestigation
from backend.forensic.image_io import (
    extract_metadata_and_provenance,
    load_rgb_image,
    validate_image_bytes,
)
from backend.forensic.pixel_dna import run_full_pixel_dna
from backend.forensic.sandbox import apply_sandbox_manipulation
from backend.models.audio_detector import AudioForensicsService
from backend.models.generator_attribution import GeneratorAttributionDetector
from backend.models.model_registry import build_model_registry
from backend.models.video_detector import VideoForensicsService
from backend.runtime_metrics import get_runtime_memory_mb
from backend.schemas.api_schemas import (
    CounterfactualRequest,
    CrossExamRequest,
    DatasetInspectRequest,
    SampleAnalyzeRequest,
    SandboxRequest,
)
from backend.services.investigation_service import (
    create_full_investigation,
    export_investigation_report,
    get_demo_samples,
    run_and_store_counterfactual,
    run_and_store_cross_exam,
    serialize_investigation,
)
from backend.services.multimodal_service import (
    cleanup_expired_media,
    export_multimodal_report,
    run_audio_forensics_case,
    run_generator_attribution_case,
    run_video_forensics_case,
    run_video_forensics_from_path,
    serialize_multimodal,
)
from backend.services.storage_guard import (
    InsufficientStorageError,
    PayloadTooLargeError,
    cleanup_stale_temp_dirs,
    get_storage_diagnostics,
    make_temp_upload_dir,
    reclaim_raw_video_sources,
    stream_upload_to_tempfile,
)

app = FastAPI(
    title="TRUEPIXEL Forensic API",
    description="Interpretable AI for Image Forgery & Deepfake Detection — Don't Just Detect. Investigate. Verify. Explain.",
    version=APP_VERSION,
)

_allow_wildcard = CORS_ORIGINS == ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=not _allow_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

# Mount generated runtime media (mount static demo samples first so they work with external disks!)
app.mount("/media/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="media_samples")
app.mount("/media", StaticFiles(directory=str(RUNTIME_DIR)), name="media")

# Cap CPU thread pools to avoid memory/arena bloat inside constrained containers
if not USE_ONNX_V1:
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
try:
    cv2.setNumThreads(1)
except Exception:
    pass

# Serialize heavy ML inference so concurrent requests cannot spike container RAM past OOM limits
_inference_lock = threading.Lock()


def _run_serialized(fn, *args, **kwargs):
    with _inference_lock:
        return fn(*args, **kwargs)


# Initialize DB & model singletons (V2 multimodal models are lazy-loaded to protect 1 GB RAM containers)
init_db()
# Sweep any expired ephemeral temp dirs left behind by crashes/restarts (safe: never touches DB/evidence)
try:
    cleanup_stale_temp_dirs(TEMP_DIR, max_age_sec=3600)
except Exception:
    pass
if USE_ONNX_V1:
    from backend.models.onnx_v1_detectors import (
        CifakeOnnxDetector,
        CommForOnnxDetector,
        ForgeryOnnxDetector,
    )

    forgery_detector = ForgeryOnnxDetector()
    ai_gen_detector = CifakeOnnxDetector()
    commfor_detector = CommForOnnxDetector()
else:
    from backend.models.ai_generated_detector import AIGeneratedDetector
    from backend.models.commfor_ai_detector import CommForAIDetector
    from backend.models.forgery_detector import ForgeryDetector

    forgery_detector = ForgeryDetector()
    ai_gen_detector = AIGeneratedDetector()
    commfor_detector = CommForAIDetector()
gen_attr_detector = GeneratorAttributionDetector()
video_detector = VideoForensicsService(commfor_detector=commfor_detector)
audio_detector = AudioForensicsService()


@app.get("/")
def root():
    return {
        "service": "TRUEPIXEL Forensic API",
        "version": APP_VERSION,
        "status": "ok",
        "health": "/api/health",
        "models": "/api/models/status",
    }


@app.get("/api/health")
def health(db: Session = Depends(get_db)):
    total_inv = db.query(Investigation).count()
    st = get_storage_diagnostics(RUNTIME_DIR, TEMP_DIR)
    return {
        "status": "ok",
        "service": "TRUEPIXEL",
        "version": APP_VERSION,
        "forgery_model_loaded": forgery_detector.loaded,
        "ai_generated_model_loaded": ai_gen_detector.loaded,
        "commfor_model_loaded": commfor_detector.loaded,
        "v2_lazy_models_enabled": bool(ENABLE_V2_LAZY_MODELS),
        "onnx_v1_mode": bool(USE_ONNX_V1),
        "onnx_subprocess_v2_enabled": bool(
            ENABLE_ONNX_SUBPROCESS_V2
            and (gen_attr_detector.onnx_fp32_path.exists() or video_detector.onnx_subprocess_enabled)
        ),
        "v2_models_loaded": {
            "generator_attribution": bool(gen_attr_detector.loaded),
            "video_deepfake_detector": bool(video_detector.loaded),
            "videomae_spatiotemporal_detector": bool(video_detector.videomae_loaded),
            "audio_deepfake_detector": bool(audio_detector.loaded),
            "aasist_onnx_detector": bool(audio_detector.aasist.loaded),
        },
        "face_detector": video_detector.face_detector_kind,
        "max_active_v2_models": MAX_ACTIVE_V2_MODELS,
        "memory_rss_mb": get_runtime_memory_mb(),
        "storage": {
            "total_mb": st["total_mb"],
            "used_mb": st["used_mb"],
            "free_mb": st["free_mb"],
            "used_pct": st["used_pct"],
            "temp_video_mb": st["temp_video_mb"],
            "temp_video_files": st["temp_video_files"],
            "warning": st["warning"],
            "critical": st["critical"],
            "warning_message": st["warning_message"],
        },
        "primary_highres_ai_model": commfor_detector.version if commfor_detector.loaded else None,
        "total_investigations": total_inv,
    }


@app.get("/api/datasets/status")
def datasets_status():
    if DATASET_REPORT_PATH.exists():
        data = json.loads(DATASET_REPORT_PATH.read_text(encoding="utf-8"))
    else:
        data = {"status": "not_inspected", "datasets": {}}
    loc = json.loads(LOCALIZATION_METRICS_PATH.read_text(encoding="utf-8")) if LOCALIZATION_METRICS_PATH.exists() else None
    cifake_insp = json.loads(CIFAKE_INSPECTION_PATH.read_text(encoding="utf-8")) if CIFAKE_INSPECTION_PATH.exists() else None
    cifake_met = json.loads(AIGEN_METRICS_PATH.read_text(encoding="utf-8")) if AIGEN_METRICS_PATH.exists() else None
    return {
        "report": data,
        "cifake_inspection": cifake_insp,
        "cifake_metrics": cifake_met,
        "localization_audit": loc,
        "demo_samples": get_demo_samples(),
    }


@app.post("/api/datasets/inspect")
async def datasets_inspect(req: DatasetInspectRequest | None = None):
    script = PROJECT_ROOT / "scripts" / "inspect_and_extract.py"
    casia_arg = req.casia_archive if (req and req.casia_archive) else str(CASIA_ARCHIVE_DEFAULT)
    gen_arg = req.genimage_segment if (req and req.genimage_segment) else str(GENIMAGE_SEGMENT_DEFAULT)

    def _run():
        return subprocess.run(
            [sys.executable, str(script), "--casia-archive", casia_arg, "--genimage-segment", gen_arg, "--no-extract"],
            capture_output=True,
            text=True,
            timeout=120,
        )

    proc = await run_in_threadpool(_run)
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=f"Inspection failed: {proc.stderr or proc.stdout}")
    return datasets_status()


@app.get("/api/models/status")
def models_status():
    # Allow hot reload if weights became available after server start
    if not forgery_detector.loaded:
        forgery_detector.reload()
    if not ai_gen_detector.loaded:
        ai_gen_detector.reload()
    if not commfor_detector.loaded:
        commfor_detector.reload()
    return {
        "models": [commfor_detector.status(), forgery_detector.status(), ai_gen_detector.status()],
        "commfor_ai_detector": commfor_detector.status(),
        "forgery_detector": forgery_detector.status(),
        "ai_generated_detector": ai_gen_detector.status(),
    }


@app.post("/api/models/reload")
def reload_models():
    forgery_detector.reload()
    ai_gen_detector.reload()
    commfor_detector.reload()
    return models_status()


@app.post("/api/models/unload-v2")
def unload_v2_models():
    """Safely release lazy-loaded V2 multimodal models to reclaim RAM."""
    with _inference_lock:
        unloaded = {
            "generator_attribution": gen_attr_detector.unload(),
            "video_deepfake_detector": video_detector.unload(),
            "audio_deepfake_detector": audio_detector.unload(),
        }
    return {"unloaded": unloaded, "memory_rss_mb": get_runtime_memory_mb()}


@app.get("/api/samples")
def list_samples():
    return {"samples": get_demo_samples()}


@app.post("/api/analyze")
async def analyze_full(file: UploadFile = File(...), db: Session = Depends(get_db)):
    raw = await file.read()
    try:
        result = await run_in_threadpool(
            _run_serialized,
            create_full_investigation,
            db,
            raw,
            file.filename or "upload.jpg",
            forgery_detector,
            ai_gen_detector,
            "user_upload",
            None,
            commfor_detector,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")


@app.post("/api/analyze/sample")
async def analyze_sample(req: SampleAnalyzeRequest, db: Session = Depends(get_db)):
    samples = {s["id"]: s for s in get_demo_samples()}
    item = samples.get(req.sample_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Sample '{req.sample_id}' not found.")
    path = SAMPLES_DIR / item["filename"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file missing on disk.")
    raw = path.read_bytes()
    result = await run_in_threadpool(
        _run_serialized,
        create_full_investigation,
        db,
        raw,
        f"{item['filename']}",
        forgery_detector,
        ai_gen_detector,
        "dataset_sample",
        None,
        commfor_detector,
    )
    if item.get("gt_mask_url"):
        result["ground_truth_mask_url"] = item["gt_mask_url"]
        result["sample_true_label"] = item["true_label"]
    return result


@app.post("/api/analyze/forgery")
async def analyze_forgery_only(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        validate_image_bytes(raw, file.filename or "upload.jpg")
        import io
        from PIL import Image
        rgb = Image.open(io.BytesIO(raw)).convert("RGB")
        res = await run_in_threadpool(forgery_detector.predict, rgb, True, None)
        res.pop("cam", None)
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/analyze/ai-generated")
async def analyze_aigen_only(file: UploadFile = File(...), model: str = "auto"):
    raw = await file.read()
    try:
        validate_image_bytes(raw, file.filename or "upload.jpg")
        import io
        from PIL import Image, ImageOps
        rgb = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        mode = (model or "auto").lower()
        if mode == "cifake":
            return await run_in_threadpool(ai_gen_detector.predict, rgb)
        if mode == "commfor":
            return await run_in_threadpool(commfor_detector.predict, rgb)
        # Auto route strictly by resolution: <=64 px -> CIFAKE, else -> CommFor-384 (primary)
        if max(rgb.size) <= 64:
            return await run_in_threadpool(ai_gen_detector.predict, rgb)
        if commfor_detector.loaded:
            return await run_in_threadpool(commfor_detector.predict, rgb)
        return await run_in_threadpool(ai_gen_detector.predict, rgb)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/forensics/analyze")
async def analyze_forensics_only(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        _probe, fmt, _mime = validate_image_bytes(raw, file.filename or "upload.jpg")
        import uuid
        tmp_dir = RUNTIME_DIR / "temp" / uuid.uuid4().hex[:8]
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_img = tmp_dir / f"in.{(Path(file.filename or 'a.jpg').suffix.lstrip('.') or 'jpg')}"
        tmp_img.write_bytes(raw)
        meta, prov = extract_metadata_and_provenance(raw, fmt)
        results = await run_in_threadpool(run_full_pixel_dna, raw, tmp_img, fmt, meta, prov, tmp_dir)
        for r in results:
            if r.get("overlay_path"):
                rel = Path(r["overlay_path"]).resolve().relative_to(RUNTIME_DIR.resolve()).as_posix()
                r["overlay_url"] = f"/media/{rel}"
        return {"metadata": meta, "provenance": prov, "tests": results}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/cross-examination/run")
async def run_cross_exam_endpoint(req: CrossExamRequest, db: Session = Depends(get_db)):
    try:
        return await run_in_threadpool(
            _run_serialized,
            run_and_store_cross_exam,
            db,
            req.investigation_id,
            req.detector,
            forgery_detector,
            ai_gen_detector,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Cross-examination failed: {exc}")


@app.post("/api/counterfactual/analyze")
async def run_counterfactual_endpoint(req: CounterfactualRequest, db: Session = Depends(get_db)):
    try:
        return await run_in_threadpool(
            _run_serialized,
            run_and_store_counterfactual,
            db,
            req.investigation_id,
            req.region.model_dump(),
            req.mask_method,
            req.detector,
            forgery_detector,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Counterfactual analysis failed: {exc}")


@app.post("/api/sandbox/manipulate")
async def sandbox_manipulate(req: SandboxRequest, db: Session = Depends(get_db)):
    src_path: Path | None = None
    src_name = "sandbox_source.jpg"
    if req.investigation_id:
        inv = db.query(Investigation).filter(Investigation.id == req.investigation_id).first()
        if not inv:
            raise HTTPException(status_code=404, detail=f"Investigation '{req.investigation_id}' not found.")
        src_path = RUNTIME_DIR / inv.image_rel_path
        src_name = inv.filename
    elif req.sample_id:
        samples = {s["id"]: s for s in get_demo_samples()}
        if req.sample_id not in samples:
            raise HTTPException(status_code=404, detail=f"Sample '{req.sample_id}' not found.")
        src_path = SAMPLES_DIR / samples[req.sample_id]["filename"]
        src_name = samples[req.sample_id]["filename"]
    else:
        raise HTTPException(status_code=400, detail="Provide either investigation_id or sample_id.")

    if not src_path.exists():
        raise HTTPException(status_code=404, detail="Source image file not found.")

    try:
        src_img = load_rgb_image(src_path)
        import uuid
        out_name = f"sandbox_{req.operation}_{uuid.uuid4().hex[:6]}.jpg"
        out_path = RUNTIME_DIR / "temp" / out_name
        raw_manip, details = await run_in_threadpool(
            apply_sandbox_manipulation,
            src_img,
            req.operation,
            req.region.model_dump(),
            {"x": req.target_x, "y": req.target_y},
            req.quality,
            out_path,
        )
        response = {
            "source_filename": src_name,
            "source_type": "sandbox_generated",
            "manipulated_filename": out_name,
            "manipulated_url": f"/media/temp/{out_name}",
            "manipulation_details": details,
        }
        if req.auto_analyze:
            inv_result = await run_in_threadpool(
                _run_serialized,
                create_full_investigation,
                db,
                raw_manip,
                out_name,
                forgery_detector,
                ai_gen_detector,
                "sandbox_generated",
                req.operation,
                commfor_detector,
            )
            response["investigation"] = inv_result
        return response
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sandbox manipulation failed: {exc}")


@app.get("/api/history")
def get_history(limit: int = 50, source_type: str | None = None, db: Session = Depends(get_db)):
    q = db.query(Investigation).order_by(Investigation.created_at.desc())
    if source_type:
        q = q.filter(Investigation.source_type == source_type)
    items = q.limit(max(1, min(200, limit))).all()
    summaries = []
    for inv in items:
        forg = next((d for d in inv.detectors if d.detector_name == "forgery_detector"), None)
        comm = next((d for d in inv.detectors if d.detector_name == "commfor_ai_detector"), None)
        cif = next((d for d in inv.detectors if d.detector_name == "ai_generated_detector"), None)
        primary_ai = comm if (comm and comm.status == "completed" and min(inv.width or 0, inv.height or 0) >= 128) else (cif if (cif and max(inv.width or 0, inv.height or 0) <= 64) else (comm or cif))
        summaries.append({
            "id": inv.id,
            "filename": inv.filename,
            "sha256": inv.sha256,
            "width": inv.width,
            "height": inv.height,
            "image_format": inv.image_format,
            "source_type": inv.source_type,
            "sandbox_action": inv.sandbox_action,
            "final_verdict": inv.final_verdict,
            "ai_score": primary_ai.score if primary_ai else None,
            "ai_label": primary_ai.predicted_label if primary_ai else None,
            "ai_detector": primary_ai.detector_name if primary_ai else None,
            "forgery_score": forg.score if forg else None,
            "forgery_label": forg.predicted_label if forg else None,
            "thumbnail_url": f"/media/{inv.thumbnail_rel_path or inv.image_rel_path}",
            "created_at": inv.created_at.isoformat() if inv.created_at else None,
            "cross_exam_count": len(inv.cross_exams),
            "counterfactual_count": len(inv.counterfactuals),
        })
    return {"items": summaries, "total": len(summaries)}


@app.get("/api/history/{inv_id}")
def get_history_item(inv_id: str, db: Session = Depends(get_db)):
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail=f"Investigation '{inv_id}' not found.")
    return serialize_investigation(inv)


@app.delete("/api/history/{inv_id}")
def delete_history_item(inv_id: str, db: Session = Depends(get_db)):
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail=f"Investigation '{inv_id}' not found.")
    db.delete(inv)
    db.commit()
    return {"deleted": inv_id}


@app.get("/api/report/{inv_id}")
def get_report_json(inv_id: str, db: Session = Depends(get_db)):
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail=f"Investigation '{inv_id}' not found.")
    return serialize_investigation(inv)


@app.post("/api/report/{inv_id}/export")
async def export_report(inv_id: str, format: str = "pdf", db: Session = Depends(get_db)):
    try:
        _out, meta = await run_in_threadpool(export_investigation_report, db, inv_id, format)
        return meta
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Report export failed: {exc}")


@app.get("/api/report/{inv_id}/download")
def download_report(inv_id: str, format: str = "pdf", db: Session = Depends(get_db)):
    fmt = "json" if format.lower() == "json" else "pdf"
    path = GENERATED_REPORTS_DIR / (f"{inv_id}_report.json" if fmt == "json" else f"{inv_id}_forensic_report.pdf")
    if not path.exists():
        path, _ = export_investigation_report(db, inv_id, fmt)
    media = "application/json" if fmt == "json" else "application/pdf"
    return FileResponse(path=str(path), media_type=media, filename=path.name)


# ==============================================================================
# TRUEPIXEL V2 — Central Model Registry & Multimodal Forensics Endpoints
# ==============================================================================

@app.get("/api/models/registry")
def models_registry():
    return build_model_registry(
        commfor_detector=commfor_detector,
        forgery_detector=forgery_detector,
        ai_gen_detector=ai_gen_detector,
        gen_attr_detector=gen_attr_detector,
        video_detector=video_detector,
        audio_detector=audio_detector,
    )


def _evict_other_v2_models(keep: str) -> None:
    """Keep peak RAM bounded on 4 GB cloud hosts by evicting inactive lazy V2 models."""
    if MAX_ACTIVE_V2_MODELS <= 0 or MAX_ACTIVE_V2_MODELS >= 3:
        return
    if keep != "attribution" and gen_attr_detector.loaded:
        gen_attr_detector.unload()
    if keep != "video" and (video_detector.loaded or video_detector.videomae_loaded):
        video_detector.unload()
    if keep != "audio" and audio_detector.loaded:
        audio_detector.unload()


@app.get("/api/system/storage")
def storage_diagnostics_endpoint():
    """Return path-free disk, inode, temp-video, and per-category storage diagnostics."""
    return get_storage_diagnostics(RUNTIME_DIR, TEMP_DIR)


@app.post("/api/system/cleanup-media")
def cleanup_media_endpoint(
    retention_days: int = MEDIA_RETENTION_DAYS,
    reclaim_raw_videos: bool = False,
    db: Session = Depends(get_db),
):
    """Remove expired V2 media/temp files; optionally reclaim archived raw source MP4 blobs safely (keeps DB rows, reports & thumbnails)."""
    result = cleanup_expired_media(retention_days)
    result["stale_temp_cleanup"] = cleanup_stale_temp_dirs(TEMP_DIR, max_age_sec=300)
    if reclaim_raw_videos:
        valid_ids = {row[0] for row in db.query(MultimodalInvestigation.id).all()}
        result["raw_video_reclaim"] = reclaim_raw_video_sources(
            RUNTIME_DIR,
            valid_db_ids=valid_ids,
            remove_orphans=True,
            max_temp_age_sec=300,
        )
    result["storage_after"] = get_storage_diagnostics(RUNTIME_DIR, TEMP_DIR)
    return result


@app.post("/api/analyze/generator-attribution")
async def analyze_generator_attribution(file: UploadFile = File(...), db: Session = Depends(get_db)):
    raw = await file.read()
    try:
        def _job():
            _evict_other_v2_models("attribution")
            return run_generator_attribution_case(db, raw, file.filename or "upload.jpg", gen_attr_detector)
        return await run_in_threadpool(_run_serialized, _job)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generator attribution failed: {exc}")


@app.post("/api/analyze/video")
async def analyze_video_endpoint(file: UploadFile = File(...), max_frames: int = 12, db: Session = Depends(get_db)):
    filename = file.filename or "upload.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )
    tmp_dir: Path | None = None
    try:
        tmp_dir = make_temp_upload_dir(prefix="tpx_vid_")
        tmp_path = tmp_dir / f"source{ext}"
        file_size, sha256_hex = await stream_upload_to_tempfile(
            file,
            tmp_path,
            max_bytes=V2_MAX_VIDEO_BYTES,
            min_reserve_bytes=V2_MIN_TEMP_FREE_MB * 1024 * 1024,
        )
        if file_size <= 0:
            raise ValueError("Uploaded video file is empty.")

        def _job():
            _evict_other_v2_models("video")
            return run_video_forensics_from_path(
                db=db,
                video_path=tmp_path,
                filename=filename,
                sha256_hex=sha256_hex,
                file_size_bytes=file_size,
                video_det=video_detector,
                max_frames=max_frames,
            )

        return await run_in_threadpool(_run_serialized, _job)
    except PayloadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except InsufficientStorageError as exc:
        raise HTTPException(status_code=507, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        if getattr(exc, "errno", None) == 28 or "No space left on device" in str(exc):
            raise HTTPException(status_code=507, detail="Server storage is full. Please retry after cleanup.")
        raise HTTPException(status_code=500, detail=f"Video analysis failed: {exc}")
    finally:
        try:
            await file.close()
        except Exception:
            pass
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/analyze/audio")
async def analyze_audio_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
    raw = await file.read()
    try:
        def _job():
            _evict_other_v2_models("audio")
            return run_audio_forensics_case(db, raw, file.filename or "upload.wav", audio_detector)
        return await run_in_threadpool(_run_serialized, _job)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio analysis failed: {exc}")


@app.get("/api/multimodal/history")
def multimodal_history(modality: str | None = None, limit: int = 50, db: Session = Depends(get_db)):
    q = db.query(MultimodalInvestigation).order_by(MultimodalInvestigation.created_at.desc())
    if modality:
        q = q.filter(MultimodalInvestigation.modality == modality)
    items = q.limit(max(1, min(200, limit))).all()
    return {"items": [serialize_multimodal(r) for r in items], "total": len(items)}


@app.get("/api/multimodal/{case_id}")
def multimodal_detail(case_id: str, db: Session = Depends(get_db)):
    rec = db.query(MultimodalInvestigation).filter(MultimodalInvestigation.id == case_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail=f"Multimodal investigation '{case_id}' not found.")
    return serialize_multimodal(rec)


@app.delete("/api/multimodal/{case_id}")
def multimodal_delete(case_id: str, db: Session = Depends(get_db)):
    rec = db.query(MultimodalInvestigation).filter(MultimodalInvestigation.id == case_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail=f"Multimodal investigation '{case_id}' not found.")
    mod_map = {"video": "video", "audio": "audio", "generator_attribution": "attribution"}
    subdir = mod_map.get(rec.modality)
    if subdir and "/" not in case_id and "\\" not in case_id and ".." not in case_id:
        case_dir = (MULTIMODAL_DIR / subdir / case_id).resolve()
        if str(case_dir).startswith(str(MULTIMODAL_DIR.resolve())) and case_dir.exists():
            shutil.rmtree(case_dir, ignore_errors=True)
    db.delete(rec)
    db.commit()
    return {"deleted": case_id}


@app.post("/api/multimodal/{case_id}/export")
async def multimodal_export(case_id: str, format: str = "pdf", db: Session = Depends(get_db)):
    try:
        _out, meta = await run_in_threadpool(export_multimodal_report, db, case_id, format)
        return meta
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Multimodal report export failed: {exc}")


@app.get("/api/multimodal/{case_id}/download")
def multimodal_download(case_id: str, format: str = "pdf", db: Session = Depends(get_db)):
    fmt = "json" if format.lower() == "json" else "pdf"
    path = GENERATED_REPORTS_DIR / (f"{case_id}_report.json" if fmt == "json" else f"{case_id}_forensic_report.pdf")
    if not path.exists():
        try:
            path, _ = export_multimodal_report(db, case_id, fmt)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
    media = "application/json" if fmt == "json" else "application/pdf"
    return FileResponse(path=str(path), media_type=media, filename=path.name)
