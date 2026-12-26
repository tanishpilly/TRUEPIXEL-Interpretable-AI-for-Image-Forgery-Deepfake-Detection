"""
Investigation Orchestration Service.

Connects ForgeryDetector, AIGeneratedDetector, PixelDNA, Cross-Examination,
Counterfactual Investigation, Evidence Fusion, Uncertainty Shield,
Evidence DNA Graph, and SQLite persistence.
"""

from __future__ import annotations

import gc
import json
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image
from sqlalchemy.orm import Session

from backend.config import GENERATED_REPORTS_DIR, RUNTIME_DIR, SAMPLES_DIR, UPLOADS_DIR
from backend.database.models import (
    CounterfactualRun,
    CrossExamRun,
    DetectorResult,
    ForensicResult,
    Investigation,
    ReportRecord,
)
from backend.forensic.counterfactual import run_counterfactual_investigation
from backend.forensic.cross_exam import run_cross_examination
from backend.forensic.evidence_fusion import build_fusion_uncertainty_and_graph
from backend.forensic.image_io import (
    compute_dhash,
    compute_sha256,
    extract_metadata_and_provenance,
    load_rgb_image,
    validate_image_bytes,
)
from backend.forensic.localization import build_candidate_localization
from backend.forensic.pixel_dna import run_full_pixel_dna
from backend.services.report_pdf import generate_investigation_pdf

if TYPE_CHECKING:
    from backend.models.ai_generated_detector import AIGeneratedDetector
    from backend.models.commfor_ai_detector import CommForAIDetector
    from backend.models.forgery_detector import ForgeryDetector


def _to_rel(path: Path | str | None) -> str | None:
    if not path:
        return None
    p = Path(path).resolve()
    try:
        return p.relative_to(RUNTIME_DIR.resolve()).as_posix()
    except ValueError:
        return None


def _media_url(rel_path: str | None) -> str | None:
    if not rel_path:
        return None
    return f"/media/{rel_path}"


def _loads(val: str | None, default: Any = None):
    if not val:
        return default
    try:
        return json.loads(val)
    except Exception:
        return default


def serialize_investigation(inv: Investigation) -> dict[str, Any]:
    detectors = [
        {
            "id": d.id,
            "detector_name": d.detector_name,
            "model_version": d.model_version,
            "status": d.status,
            "predicted_label": d.predicted_label,
            "score": d.score,
            "probabilities": _loads(d.probabilities_json),
            "heatmap_rel_path": d.heatmap_rel_path,
            "heatmap_url": _media_url(d.heatmap_rel_path),
            "heatmap_type": d.heatmap_type,
            "explanation": d.explanation,
            "limitations": _loads(d.limitations_json, []),
            "inference_ms": d.inference_ms,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }
        for d in inv.detectors
    ]
    forensics = [
        {
            "id": f.id,
            "test_name": f.test_name,
            "status": f.status,
            "signal_score": f.signal_score,
            "indicator_level": f.indicator_level,
            "summary": f.summary,
            "metrics": _loads(f.metrics_json, {}),
            "overlay_rel_path": f.overlay_rel_path,
            "overlay_url": _media_url(f.overlay_rel_path),
            "map_type": f.map_type,
            "suspicious_regions": _loads(f.suspicious_regions_json, []),
            "limitations": _loads(f.limitations_json, []),
            "created_at": f.created_at.isoformat() if f.created_at else None,
        }
        for f in inv.forensics
    ]
    cross_exams = [
        {
            "id": ce.id,
            "detector_name": ce.detector_name,
            "model_version": ce.model_version,
            "baseline_label": ce.baseline_label,
            "baseline_prob": ce.baseline_prob,
            "stability_score": ce.stability_score,
            "consistency_rate": ce.consistency_rate,
            "mean_abs_delta": ce.mean_abs_delta,
            "max_abs_delta": ce.max_abs_delta,
            "localization_stability": ce.localization_stability,
            "prediction_flips": ce.prediction_flips,
            "summary": ce.summary,
            "transforms": _loads(ce.transforms_json, []),
            "limitations": _loads(ce.limitations_json, []),
            "created_at": ce.created_at.isoformat() if ce.created_at else None,
        }
        for ce in inv.cross_exams
    ]
    counterfactuals = [
        {
            "id": cf.id,
            "detector_name": cf.detector_name,
            "mask_method": cf.mask_method,
            "region": _loads(cf.region_json, {}),
            "original_label": cf.original_label,
            "original_prob": cf.original_prob,
            "masked_label": cf.masked_label,
            "masked_prob": cf.masked_prob,
            "delta_prob": cf.delta_prob,
            "overlay_rel_path": cf.overlay_rel_path,
            "overlay_url": _media_url(cf.overlay_rel_path),
            "comparisons": _loads(cf.comparison_json, []),
            "explanation": cf.explanation,
            "created_at": cf.created_at.isoformat() if cf.created_at else None,
        }
        for cf in inv.counterfactuals
    ]
    reports = [
        {
            "id": r.id,
            "format": r.format,
            "download_url": f"/api/report/{inv.id}/download?format={r.format}",
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in inv.reports
    ]
    return {
        "id": inv.id,
        "filename": inv.filename,
        "sha256": inv.sha256,
        "perceptual_hash": inv.perceptual_hash,
        "mime_type": inv.mime_type,
        "image_format": inv.image_format,
        "width": inv.width,
        "height": inv.height,
        "file_size_bytes": inv.file_size_bytes,
        "source_type": inv.source_type,
        "sandbox_action": inv.sandbox_action,
        "image_rel_path": inv.image_rel_path,
        "image_url": _media_url(inv.image_rel_path),
        "thumbnail_url": _media_url(inv.thumbnail_rel_path) or _media_url(inv.image_rel_path),
        "status": inv.status,
        "final_verdict": inv.final_verdict,
        "verdict_summary": inv.verdict_summary,
        "metadata": _loads(inv.metadata_json, {}),
        "provenance": _loads(inv.provenance_json, {}),
        "localization": build_candidate_localization(forensics),
        "fusion": _loads(inv.fusion_json, {}),
        "uncertainty": _loads(inv.uncertainty_json, {}),
        "graph": _loads(inv.graph_json, {"nodes": [], "edges": []}),
        "detectors": detectors,
        "forensics": forensics,
        "cross_exams": cross_exams,
        "counterfactuals": counterfactuals,
        "reports": reports,
        "created_at": inv.created_at.isoformat() if inv.created_at else None,
    }


def _refresh_fusion_and_graph(db: Session, inv: Investigation) -> None:
    data = serialize_investigation(inv)
    fusion, uncertainty, graph = build_fusion_uncertainty_and_graph(
        investigation=data,
        detectors=data["detectors"],
        forensics=data["forensics"],
        cross_exams=data["cross_exams"],
        counterfactuals=data["counterfactuals"],
    )
    inv.final_verdict = fusion["final_verdict"]
    inv.verdict_summary = fusion["reasoning"]
    inv.fusion_json = json.dumps(fusion)
    inv.uncertainty_json = json.dumps(uncertainty)
    inv.graph_json = json.dumps(graph)
    db.commit()
    db.refresh(inv)


def create_full_investigation(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    forgery_det: ForgeryDetector,
    aigen_det: AIGeneratedDetector,
    source_type: str = "user_upload",
    sandbox_action: str | None = None,
    commfor_det: CommForAIDetector | None = None,
) -> dict[str, Any]:
    pil_probe, img_format, mime_type = validate_image_bytes(raw_bytes, filename)
    inv_id = f"TPX-{uuid.uuid4().hex[:10].upper()}"
    ext = Path(filename or "image.jpg").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}:
        ext = ".jpg"

    inv_dir = UPLOADS_DIR / inv_id
    inv_dir.mkdir(parents=True, exist_ok=True)
    orig_path = inv_dir / f"original{ext}"
    orig_path.write_bytes(raw_bytes)  # Original image bytes preserved unmodified!

    rgb_img = load_rgb_image(orig_path)
    width, height = rgb_img.size
    sha256 = compute_sha256(raw_bytes)
    dhash = compute_dhash(rgb_img)
    metadata, provenance = extract_metadata_and_provenance(raw_bytes, img_format)

    # Save web-friendly preview PNG if original is TIFF/BMP (browsers don't render TIFF natively)
    preview_rel = _to_rel(orig_path)
    if img_format in {"TIFF", "BMP"}:
        preview_path = inv_dir / "preview.png"
        rgb_img.save(preview_path, format="PNG")
        preview_rel = _to_rel(preview_path)

    inv = Investigation(
        id=inv_id,
        filename=Path(filename).name[:250],
        sha256=sha256,
        perceptual_hash=dhash,
        mime_type=mime_type,
        image_format=img_format,
        width=width,
        height=height,
        file_size_bytes=len(raw_bytes),
        source_type=source_type,
        sandbox_action=sandbox_action,
        image_rel_path=preview_rel or "",
        thumbnail_rel_path=preview_rel,
        status="processing",
    )
    db.add(inv)
    inv.metadata_json = json.dumps(metadata)
    inv.provenance_json = json.dumps(provenance)
    db.commit()

    try:
        # 1. Forgery Detector (CASIA 2.0) + Grad-CAM
        gradcam_path = inv_dir / "gradcam_forgery.png"
        f_res = forgery_det.predict(rgb_img, want_cam=True, cam_out_path=gradcam_path)
        f_res.pop("cam", None)
        db.add(DetectorResult(
            investigation_id=inv_id,
            detector_name=f_res["detector_name"],
            model_version=f_res["model_version"],
            status=f_res["status"],
            predicted_label=f_res["predicted_label"],
            score=f_res["score"],
            probabilities_json=json.dumps(f_res["probabilities"]) if f_res["probabilities"] else None,
            heatmap_rel_path=_to_rel(f_res["heatmap_path"]),
            heatmap_type=f_res["heatmap_type"],
            explanation=f_res["explanation"],
            limitations_json=json.dumps(f_res["limitations"]),
            inference_ms=f_res["inference_ms"],
        ))
        del f_res
        gc.collect()

        # 2. AI-Generated Detector — Primary High-Res (CommFor-384, ViT-S/16 CVPR 2025)
        if commfor_det is not None:
            cf_res = commfor_det.predict(rgb_img)
            db.add(DetectorResult(
                investigation_id=inv_id,
                detector_name=cf_res["detector_name"],
                model_version=cf_res["model_version"],
                status=cf_res["status"],
                predicted_label=cf_res["predicted_label"],
                score=cf_res["score"],
                probabilities_json=json.dumps(cf_res["probabilities"]) if cf_res["probabilities"] else None,
                heatmap_rel_path=_to_rel(cf_res["heatmap_path"]),
                heatmap_type=cf_res["heatmap_type"],
                explanation=cf_res["explanation"],
                limitations_json=json.dumps(cf_res["limitations"]),
                inference_ms=cf_res["inference_ms"],
            ))
            del cf_res
            gc.collect()

        # 3. Secondary / Low-Res Reference AI-Generated Detector (CIFAKE 32x32)
        ai_res = aigen_det.predict(rgb_img)
        db.add(DetectorResult(
            investigation_id=inv_id,
            detector_name=ai_res["detector_name"],
            model_version=ai_res["model_version"],
            status=ai_res["status"],
            predicted_label=ai_res["predicted_label"],
            score=ai_res["score"],
            probabilities_json=json.dumps(ai_res["probabilities"]) if ai_res["probabilities"] else None,
            heatmap_rel_path=_to_rel(ai_res["heatmap_path"]),
            heatmap_type=ai_res["heatmap_type"],
            explanation=ai_res["explanation"],
            limitations_json=json.dumps(ai_res["limitations"]),
            inference_ms=ai_res["inference_ms"],
        ))
        del ai_res, rgb_img
        gc.collect()

        # 4. PixelDNA 6-test forensic suite
        dna_results = run_full_pixel_dna(
            raw_bytes=raw_bytes,
            image_path=orig_path,
            img_format=img_format,
            metadata=metadata,
            provenance=provenance,
            out_dir=inv_dir,
        )
        for item in dna_results:
            db.add(ForensicResult(
                investigation_id=inv_id,
                test_name=item["test_name"],
                status=item["status"],
                signal_score=item["signal_score"],
                indicator_level=item["indicator_level"],
                summary=item["summary"],
                metrics_json=json.dumps(item["metrics"]),
                overlay_rel_path=_to_rel(item["overlay_path"]),
                map_type=item["map_type"],
                suspicious_regions_json=json.dumps(item["suspicious_regions"]),
                limitations_json=json.dumps(item["limitations"]),
            ))
        del dna_results

        inv.status = "completed"
        db.commit()
        db.refresh(inv)
        _refresh_fusion_and_graph(db, inv)
        gc.collect()
        return serialize_investigation(inv)
    except Exception as exc:
        db.rollback()
        try:
            failed_inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
            if failed_inv is not None:
                failed_inv.status = "failed"
                failed_inv.verdict_summary = f"Analysis failed before completion: {exc}"
                db.commit()
        except Exception:
            db.rollback()
        gc.collect()
        raise


def run_and_store_cross_exam(
    db: Session,
    inv_id: str,
    detector_name: str,
    forgery_det: ForgeryDetector,
    aigen_det: AIGeneratedDetector,
) -> dict[str, Any]:
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise ValueError(f"Investigation '{inv_id}' not found.")

    img_path = RUNTIME_DIR / inv.image_rel_path
    rgb_img = load_rgb_image(img_path)

    if detector_name == "forgery_detector":
        if not forgery_det.loaded:
            raise ValueError("ForgeryDetector checkpoint is not loaded.")
        ce = run_cross_examination(
            original_img=rgb_img,
            predict_fn=lambda im, wc: forgery_det.predict(im, want_cam=wc),
            detector_name="forgery_detector",
            model_version=forgery_det.version,
        )
    elif detector_name == "ai_generated_detector":
        if not aigen_det.loaded:
            raise ValueError("AIGeneratedDetector checkpoint (CIFAKE) is not loaded.")
        ce = run_cross_examination(
            original_img=rgb_img,
            predict_fn=lambda im, _wc: {
                "label": aigen_det.predict(im)["predicted_label"],
                "prob": aigen_det.predict(im)["score"],
                "cam": None,
            },
            detector_name="ai_generated_detector",
            model_version=aigen_det.version,
        )
    else:
        raise ValueError(f"Unsupported detector '{detector_name}'.")

    db.add(CrossExamRun(
        investigation_id=inv_id,
        detector_name=ce["detector_name"],
        model_version=ce["model_version"],
        baseline_label=ce["baseline_label"],
        baseline_prob=ce["baseline_prob"],
        stability_score=ce["stability_score"],
        consistency_rate=ce["consistency_rate"],
        mean_abs_delta=ce["mean_abs_delta"],
        max_abs_delta=ce["max_abs_delta"],
        localization_stability=ce["localization_stability"],
        prediction_flips=ce["prediction_flips"],
        summary=ce["summary"],
        transforms_json=json.dumps(ce["transforms"]),
        limitations_json=json.dumps(ce["limitations"]),
    ))
    db.commit()
    db.refresh(inv)
    _refresh_fusion_and_graph(db, inv)
    return {"cross_exam": ce, "investigation": serialize_investigation(inv)}


def run_and_store_counterfactual(
    db: Session,
    inv_id: str,
    region: dict[str, float],
    mask_method: str,
    detector_name: str,
    forgery_det: ForgeryDetector,
) -> dict[str, Any]:
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise ValueError(f"Investigation '{inv_id}' not found.")
    if not forgery_det.loaded:
        raise ValueError("ForgeryDetector checkpoint is not loaded.")

    img_path = RUNTIME_DIR / inv.image_rel_path
    rgb_img = load_rgb_image(img_path)
    out_path = UPLOADS_DIR / inv_id / f"counterfactual_{uuid.uuid4().hex[:6]}.png"

    cf = run_counterfactual_investigation(
        original_img=rgb_img,
        region=region,
        predict_fn=lambda im, _wc: forgery_det.predict(im, want_cam=False),
        detector_name=detector_name,
        mask_method=mask_method,
        out_path=out_path,
    )
    rel_out = _to_rel(out_path)
    db.add(CounterfactualRun(
        investigation_id=inv_id,
        detector_name=cf["detector_name"],
        mask_method=cf["mask_method"],
        region_json=json.dumps(cf["region"]),
        original_label=cf["original_label"],
        original_prob=cf["original_prob"],
        masked_label=cf["masked_label"],
        masked_prob=cf["masked_prob"],
        delta_prob=cf["delta_prob"],
        overlay_rel_path=rel_out,
        comparison_json=json.dumps(cf["comparisons"]),
        explanation=cf["explanation"],
    ))
    db.commit()
    db.refresh(inv)
    _refresh_fusion_and_graph(db, inv)
    cf["overlay_url"] = _media_url(rel_out)
    return {"counterfactual": cf, "investigation": serialize_investigation(inv)}


def export_investigation_report(db: Session, inv_id: str, fmt: str = "pdf") -> tuple[Path, dict[str, Any]]:
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise ValueError(f"Investigation '{inv_id}' not found.")
    data = serialize_investigation(inv)
    if fmt.lower() == "json":
        out = GENERATED_REPORTS_DIR / f"{inv_id}_report.json"
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        fmt = "pdf"
        out = GENERATED_REPORTS_DIR / f"{inv_id}_forensic_report.pdf"
        generate_investigation_pdf(data, out)

    db.add(ReportRecord(investigation_id=inv_id, format=fmt.lower(), file_rel_path=_to_rel(out) or ""))
    db.commit()
    return out, {"investigation_id": inv_id, "format": fmt.lower(), "download_url": f"/api/report/{inv_id}/download?format={fmt.lower()}"}


def get_demo_samples() -> list[dict[str, Any]]:
    manifest = SAMPLES_DIR / "manifest.json"
    if not manifest.exists():
        return []
    try:
        items = json.loads(manifest.read_text(encoding="utf-8"))
        for it in items:
            it["image_url"] = f"/media/samples/{it['filename']}"
            if it.get("gt_mask_filename"):
                it["gt_mask_url"] = f"/media/samples/{it['gt_mask_filename']}"
        return items
    except Exception:
        return []
