"""
TRUEPIXEL V2 — Multimodal Investigation Orchestration & PDF Report Service.

Handles Generator Attribution, Video Forensics, and Audio Forensics cases:
  - Strict extension / size / content validation
  - SHA-256 content digesting
  - Safe runtime storage with explicit retention metadata
  - Additive SQLite/Postgres persistence in `multimodal_investigations`
  - Unified ReportLab PDF & JSON dossier export
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import Session

from backend.config import (
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    ATTRIBUTION_DIR,
    AUDIO_DIR,
    GENERATED_REPORTS_DIR,
    MEDIA_RETENTION_DAYS,
    RUNTIME_DIR,
    V2_MAX_AUDIO_BYTES,
    V2_MAX_VIDEO_BYTES,
    V2_MIN_PERSISTENT_FREE_MB,
    VIDEO_DIR,
)
from backend.services.storage_guard import (
    InsufficientStorageError,
    PayloadTooLargeError,
    ensure_free_space,
)
from backend.database.models import MultimodalInvestigation
from backend.forensic.image_io import extract_metadata_and_provenance, load_rgb_image, validate_image_bytes
from backend.models.audio_detector import AudioForensicsService
from backend.models.generator_attribution import GeneratorAttributionDetector
from backend.models.video_detector import VideoForensicsService


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _to_rel(path: Path | None) -> str | None:
    if not path:
        return None
    try:
        return path.resolve().relative_to(RUNTIME_DIR.resolve()).as_posix()
    except ValueError:
        return None


def _esc(val: Any) -> str:
    return str(val if val is not None else "—").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def cleanup_expired_media(retention_days: int = MEDIA_RETENTION_DAYS) -> dict[str, Any]:
    """Remove V2 multimodal uploaded media & temp files older than `retention_days`."""
    import shutil
    import time

    cutoff = time.time() - max(1, int(retention_days)) * 86400.0
    removed_dirs = 0
    reclaimed_bytes = 0
    for root_dir in (ATTRIBUTION_DIR, VIDEO_DIR, AUDIO_DIR):
        if not root_dir.exists():
            continue
        for child in list(root_dir.iterdir()):
            if not child.is_dir():
                continue
            try:
                if child.stat().st_mtime < cutoff:
                    size = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
                    shutil.rmtree(child, ignore_errors=True)
                    removed_dirs += 1
                    reclaimed_bytes += size
            except Exception:
                continue
    return {
        "retention_days": max(1, int(retention_days)),
        "removed_case_dirs": removed_dirs,
        "reclaimed_mb": round(reclaimed_bytes / (1024.0 * 1024.0), 3),
    }


def serialize_multimodal(rec: MultimodalInvestigation) -> dict[str, Any]:
    result = json.loads(rec.result_json) if rec.result_json else {}
    return {
        "id": rec.id,
        "modality": rec.modality,
        "filename": rec.filename,
        "sha256": rec.sha256,
        "file_size_bytes": rec.file_size_bytes,
        "media_url": f"/media/{rec.media_rel_path}" if rec.media_rel_path else None,
        "status": rec.status,
        "final_verdict": rec.final_verdict,
        "primary_score": rec.primary_score,
        "model_version": rec.model_version,
        "summary": rec.summary,
        "retention_days": MEDIA_RETENTION_DAYS,
        "result": result,
        "report_download_url": f"/api/multimodal/{rec.id}/download?format=pdf",
        "json_download_url": f"/api/multimodal/{rec.id}/download?format=json",
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
    }


def run_generator_attribution_case(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    attr_det: GeneratorAttributionDetector,
) -> dict[str, Any]:
    _probe, img_fmt, _mime = validate_image_bytes(raw_bytes, filename)
    case_id = f"ATTR-{uuid.uuid4().hex[:10].upper()}"
    ext = Path(filename or "image.jpg").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}:
        ext = ".jpg"

    case_dir = ATTRIBUTION_DIR / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    orig_path = case_dir / f"original{ext}"
    orig_path.write_bytes(raw_bytes)
    rgb = load_rgb_image(orig_path)
    preview_rel = _to_rel(orig_path)
    if img_fmt in {"TIFF", "BMP"}:
        prev = case_dir / "preview.png"
        rgb.save(prev, format="PNG")
        preview_rel = _to_rel(prev)

    metadata, provenance = extract_metadata_and_provenance(raw_bytes, img_fmt)
    rec = MultimodalInvestigation(
        id=case_id,
        modality="generator_attribution",
        filename=Path(filename).name[:250],
        sha256=_sha256(raw_bytes),
        file_size_bytes=len(raw_bytes),
        media_rel_path=preview_rel,
        status="processing",
    )
    db.add(rec)
    db.commit()

    try:
        res = attr_det.predict(rgb, metadata=metadata, provenance=provenance)
        res["image_metadata"] = {
            "format": img_fmt,
            "width": rgb.size[0],
            "height": rgb.size[1],
            "has_exif": metadata.get("has_exif", False),
            "exif_tag_count": metadata.get("exif_tag_count", 0),
        }
        res["provenance"] = provenance
        rec.status = res["status"]
        rec.final_verdict = res["predicted_generator"]
        rec.primary_score = res["confidence"]
        rec.model_version = res["model_version"]
        rec.summary = res["explanation"]
        rec.result_json = json.dumps(res)
        db.commit()
        db.refresh(rec)
        return serialize_multimodal(rec)
    except Exception as exc:
        rec.status = "failed"
        rec.summary = f"Generator attribution failed: {exc}"
        db.commit()
        raise


def run_video_forensics_from_path(
    db: Session,
    video_path: Path,
    filename: str,
    sha256_hex: str,
    file_size_bytes: int,
    video_det: VideoForensicsService,
    max_frames: int = 12,
) -> dict[str, Any]:
    """
    Analyze a video stored in a caller-owned ephemeral temp path.
    Stores ONLY tiny extracted frame thumbnails (~120 KB) in persistent VIDEO_DIR;
    NEVER copies the raw MP4 onto the persistent volume.
    Cleans up `case_dir` automatically if analysis fails.
    """
    if file_size_bytes <= 0:
        raise ValueError("Uploaded video file is empty.")
    if file_size_bytes > V2_MAX_VIDEO_BYTES:
        raise PayloadTooLargeError(f"Video exceeds max size limit ({V2_MAX_VIDEO_BYTES // (1024*1024)} MB).")
    ext = Path(filename or "video.mp4").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}")

    # Pre-flight check on persistent volume for tiny thumbnails + SQLite row (~2 MB + safety reserve)
    ensure_free_space(
        VIDEO_DIR,
        required_bytes=2 * 1024 * 1024,
        min_reserve_bytes=V2_MIN_PERSISTENT_FREE_MB * 1024 * 1024,
        label="persistent",
    )

    case_id = f"VID-{uuid.uuid4().hex[:10].upper()}"
    case_dir = VIDEO_DIR / case_id
    try:
        case_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if getattr(exc, "errno", None) == 28:
            raise InsufficientStorageError("Persistent storage volume is full; run media cleanup before uploading.") from exc
        raise

    rec = MultimodalInvestigation(
        id=case_id,
        modality="video",
        filename=Path(filename).name[:250],
        sha256=sha256_hex,
        file_size_bytes=file_size_bytes,
        media_rel_path=None,  # Raw video is NOT retained on persistent storage
        status="processing",
    )
    db.add(rec)
    db.commit()

    try:
        res = video_det.analyze_video(video_path, case_dir, max_frames=max(3, min(16, max_frames)))
        # Point media_rel_path to first extracted thumbnail so history/detail cards have a preview
        frames = res.get("frames") or []
        if frames and frames[0].get("thumbnail_rel_path"):
            rec.media_rel_path = frames[0]["thumbnail_rel_path"]
        rec.status = res["status"]
        rec.final_verdict = res["final_verdict"]
        rec.primary_score = res["video_deepfake_score"]
        rec.model_version = res["model_version"]
        rec.summary = res["reasoning"]
        rec.result_json = json.dumps(res)
        db.commit()
        db.refresh(rec)
        return serialize_multimodal(rec)
    except OSError as exc:
        shutil.rmtree(case_dir, ignore_errors=True)
        rec.status = "failed"
        rec.summary = f"Video analysis storage error: {exc}"
        db.commit()
        if getattr(exc, "errno", None) == 28:
            raise InsufficientStorageError("Persistent storage volume ran out of space during video analysis.") from exc
        raise
    except Exception as exc:
        shutil.rmtree(case_dir, ignore_errors=True)
        rec.status = "failed"
        rec.summary = f"Video analysis failed: {exc}"
        db.commit()
        raise


def run_video_forensics_case(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    video_det: VideoForensicsService,
    max_frames: int = 12,
) -> dict[str, Any]:
    """Backward-compatible wrapper using an auto-deleted ephemeral temp directory."""
    if not raw_bytes:
        raise ValueError("Uploaded video file is empty.")
    if len(raw_bytes) > V2_MAX_VIDEO_BYTES:
        raise PayloadTooLargeError(f"Video exceeds max size limit ({V2_MAX_VIDEO_BYTES // (1024*1024)} MB).")
    ext = Path(filename or "video.mp4").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="tpx_vid_"))
    try:
        tmp_path = tmp_dir / f"source{ext}"
        tmp_path.write_bytes(raw_bytes)
        return run_video_forensics_from_path(
            db=db,
            video_path=tmp_path,
            filename=filename,
            sha256_hex=_sha256(raw_bytes),
            file_size_bytes=len(raw_bytes),
            video_det=video_det,
            max_frames=max_frames,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_audio_forensics_case(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    audio_det: AudioForensicsService,
) -> dict[str, Any]:
    if not raw_bytes:
        raise ValueError("Uploaded audio file is empty.")
    if len(raw_bytes) > V2_MAX_AUDIO_BYTES:
        raise ValueError(f"Audio exceeds max size limit ({V2_MAX_AUDIO_BYTES // (1024*1024)} MB).")
    ext = Path(filename or "audio.wav").suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio format '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}")

    case_id = f"AUD-{uuid.uuid4().hex[:10].upper()}"
    case_dir = AUDIO_DIR / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    audio_path = case_dir / f"source{ext}"
    audio_path.write_bytes(raw_bytes)

    rec = MultimodalInvestigation(
        id=case_id,
        modality="audio",
        filename=Path(filename).name[:250],
        sha256=_sha256(raw_bytes),
        file_size_bytes=len(raw_bytes),
        media_rel_path=_to_rel(audio_path),
        status="processing",
    )
    db.add(rec)
    db.commit()

    try:
        res = audio_det.analyze_audio(audio_path, case_dir)
        rec.status = res["status"]
        rec.final_verdict = res["final_verdict"]
        rec.primary_score = res["synthetic_audio_score"]
        rec.model_version = res["model_version"]
        rec.summary = res["reasoning"]
        rec.result_json = json.dumps(res)
        db.commit()
        db.refresh(rec)
        return serialize_multimodal(rec)
    except Exception as exc:
        rec.status = "failed"
        rec.summary = f"Audio analysis failed: {exc}"
        db.commit()
        raise


def _rl_img(rel_path: str | None, max_w: float = 165 * mm, max_h: float = 55 * mm) -> RLImage | None:
    if not rel_path:
        return None
    full = (RUNTIME_DIR / rel_path).resolve()
    if not full.exists():
        return None
    try:
        im = RLImage(str(full))
        iw, ih = im.imageWidth, im.imageHeight
        if iw <= 0 or ih <= 0:
            return None
        s = min(max_w / iw, max_h / ih, 1.0)
        im.drawWidth = iw * s
        im.drawHeight = ih * s
        return im
    except Exception:
        return None


def export_multimodal_report(db: Session, case_id: str, fmt: str = "pdf") -> tuple[Path, dict[str, Any]]:
    rec = db.query(MultimodalInvestigation).filter(MultimodalInvestigation.id == case_id).first()
    if not rec:
        raise ValueError(f"Multimodal investigation '{case_id}' not found.")
    data = serialize_multimodal(rec)
    fmt_low = "json" if fmt.lower() == "json" else "pdf"
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if fmt_low == "json":
        out = GENERATED_REPORTS_DIR / f"{case_id}_report.json"
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        out = GENERATED_REPORTS_DIR / f"{case_id}_forensic_report.pdf"
        _build_multimodal_pdf(data, out)

    rec.report_rel_path = _to_rel(out)
    db.commit()
    return out, {
        "investigation_id": case_id,
        "format": fmt_low,
        "download_url": f"/api/multimodal/{case_id}/download?format={fmt_low}",
    }


def _build_multimodal_pdf(data: dict[str, Any], out_path: Path) -> None:
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"TRUEPIXEL V2 Report - {data['id']}",
    )
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("MMTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#171512"), fontName="Helvetica-Bold")
    sub_s = ParagraphStyle("MMSub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#C96A3A"), spaceAfter=8, fontName="Helvetica-Bold")
    h2_s = ParagraphStyle("MMH2", parent=styles["Heading2"], fontSize=11, textColor=colors.HexColor("#171512"), spaceBefore=10, spaceAfter=4, fontName="Helvetica-Bold")
    body_s = ParagraphStyle("MMBody", parent=styles["Normal"], fontSize=8.8, leading=12.5, textColor=colors.HexColor("#2A2723"), spaceAfter=3)
    res = data.get("result") or {}

    story: list[Any] = [
        Paragraph(f"TRUEPIXEL V2 — {data['modality'].replace('_', ' ').upper()} FORENSIC REPORT", title_s),
        Paragraph("Don't Just Detect. Investigate. Verify. Explain.", sub_s),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#C96A3A"), spaceAfter=8),
    ]

    tbl = Table(
        [
            [Paragraph(f"<b>Case ID:</b> {_esc(data['id'])}", body_s), Paragraph(f"<b>Verdict:</b> {_esc(data['final_verdict'])}", body_s)],
            [Paragraph(f"<b>Filename:</b> {_esc(data['filename'])}", body_s), Paragraph(f"<b>Status:</b> {_esc(data['status'])}", body_s)],
            [Paragraph(f"<b>SHA-256:</b> {_esc(data['sha256'])}", body_s), Paragraph(f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", body_s)],
            [Paragraph(f"<b>Model:</b> {_esc(data.get('model_version'))}", body_s), Paragraph(f"<b>Score:</b> {_esc(data.get('primary_score'))}", body_s)],
        ],
        colWidths=[108 * mm, 70 * mm],
    )
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F4F2EE")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D2CCC3")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 6))
    fs = res.get("forensic_structure") or {}
    if fs:
        story.append(Paragraph("Forensic Evidence Summary (6-Part Jury Structure)", h2_s))
        sval = fs.get("measured_score_value")
        sval_txt = f"{float(sval)*100:.2f}%" if isinstance(sval, (int, float)) else "N/A"
        frows = [
            [Paragraph("<b>1. Overall Assessment</b>", body_s), Paragraph(_esc(fs.get("overall_assessment")), body_s)],
            [Paragraph("<b>Authenticity Status</b>", body_s), Paragraph(_esc(fs.get("authenticity_status", "NOT ESTABLISHED")), body_s)],
            [Paragraph("<b>2. Model Prediction</b>", body_s), Paragraph(_esc(fs.get("model_prediction")), body_s)],
            [Paragraph("<b>3. Measured Score</b>", body_s), Paragraph(f"{_esc(sval_txt)} — {_esc(fs.get('measured_score_label'))}", body_s)],
            [Paragraph("<b>Domain Status</b>", body_s), Paragraph(_esc(fs.get("domain_status")), body_s)],
        ]
        ftbl = Table(frows, colWidths=[52 * mm, 126 * mm])
        ftbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F4F2EE")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D2CCC3")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(ftbl)
        story.append(Spacer(1, 4))
        ev_obs = fs.get("evidence_observed") or []
        if ev_obs:
            story.append(Paragraph("<b>4. Evidence Actually Observed</b>", body_s))
            for item in ev_obs:
                story.append(Paragraph(f"• {_esc(item)}", body_s))
        dne = fs.get("does_not_establish") or []
        if dne:
            story.append(Paragraph("<b>6. What This Result Does NOT Establish</b>", body_s))
            for item in dne:
                story.append(Paragraph(f"• {_esc(item)}", body_s))
    else:
        story.append(Paragraph("Assessment Summary", h2_s))
        story.append(Paragraph(_esc(data.get("summary")), body_s))

    # Modality-specific plates
    if data["modality"] == "audio":
        wf = _rl_img(res.get("waveform_rel_path"), max_w=170 * mm, max_h=44 * mm)
        sp = _rl_img(res.get("spectrogram_rel_path"), max_w=170 * mm, max_h=52 * mm)
        if wf:
            story.append(Paragraph("Waveform Evidence", h2_s))
            story.append(wf)
        if sp:
            story.append(Paragraph("Spectrogram Evidence", h2_s))
            story.append(sp)
        ac = res.get("acoustic_features") or {}
        if ac:
            story.append(Paragraph("Acoustic Features", h2_s))
            rows = [[_esc(k), _esc(v)] for k, v in ac.items()]
            story.append(Table(rows, colWidths=[75 * mm, 95 * mm], style=[("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
    elif data["modality"] == "video":
        vm = res.get("video_metadata") or {}
        tc = res.get("temporal_consistency") or {}
        branches = res.get("branch_scores") or {}
        if branches:
            story.append(Paragraph("Multi-Branch Specialist Scores (Independent, Uncalibrated)", h2_s))
            brows = [["Specialist Branch", "Status", "Agg. Score", "Flagged Frames", "Triggered"]]
            for binfo in branches.values():
                sc = binfo.get("agg_score")
                sc_txt = f"{float(sc)*100:.1f}%" if isinstance(sc, (int, float)) else "N/A"
                fl = binfo.get("flagged_frames")
                nf = binfo.get("frames_scored")
                fl_txt = f"{fl}/{nf}" if isinstance(fl, int) and isinstance(nf, int) else "—"
                brows.append([
                    _esc(binfo.get("label")),
                    _esc(binfo.get("status")),
                    sc_txt,
                    fl_txt,
                    "YES" if binfo.get("triggered") else "no",
                ])
            story.append(Table(brows, colWidths=[66 * mm, 26 * mm, 24 * mm, 32 * mm, 22 * mm], style=[("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")), ("FONTSIZE", (0, 0), (-1, -1), 7.8)]))
        story.append(Paragraph("Video Metadata & Temporal Consistency", h2_s))
        rows = [[_esc(k), _esc(v)] for k, v in list(vm.items()) + list(tc.items())]
        story.append(Table(rows, colWidths=[80 * mm, 90 * mm], style=[("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
        susp = res.get("suspicious_frames") or []
        if susp:
            story.append(Paragraph("Suspicious Frame Timestamps", h2_s))
            srows = [["Frame", "Timestamp (s)", "Uncalibrated Score", "Target"]] + [[str(x["frame_index"]), str(x["timestamp_sec"]), str(x["score"]), str(x["target"])] for x in susp]
            story.append(Table(srows, colWidths=[30 * mm, 40 * mm, 40 * mm, 60 * mm], style=[("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
        # Embed up to 2 sampled frame thumbnails
        for fr in (res.get("frames") or [])[:2]:
            im = _rl_img(fr.get("thumbnail_rel_path"), max_w=82 * mm, max_h=48 * mm)
            if im:
                story.append(Spacer(1, 3))
                story.append(Paragraph(f"Frame {fr['frame_index']} ({fr['timestamp_sec']}s) — Uncalibrated Score: {fr.get('deepfake_score')}", body_s))
                story.append(im)
    elif data["modality"] == "generator_attribution":
        ranked = res.get("ranked_predictions") or []
        if ranked:
            story.append(Paragraph("Ranked Model-Class Scores (Uncalibrated)", h2_s))
            rrows = [["Model Class", "Raw Label", "Uncalibrated Score"]] + [[r["display_name"], r["raw_class"], f"{r['probability']*100:.2f}%"] for r in ranked]
            story.append(Table(rrows, colWidths=[85 * mm, 40 * mm, 45 * mm], style=[("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
        ev = res.get("supporting_evidence") or []
        if ev:
            story.append(Paragraph("Supporting Evidence (Metadata / Provenance / Watermark)", h2_s))
            for e in ev:
                story.append(Paragraph(f"<b>{_esc(e['source'])}:</b> {_esc(e['finding'])} ({_esc(e.get('note', ''))})", body_s))

    lims = fs.get("scope_and_limitations") or res.get("limitations") or []
    if lims:
        story.append(Paragraph("5. Model Scope & Limitations", h2_s))
        for l in lims:
            story.append(Paragraph(f"• {_esc(l)}", body_s))

    doc.build(story)
