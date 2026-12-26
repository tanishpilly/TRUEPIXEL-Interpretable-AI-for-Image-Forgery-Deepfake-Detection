"""
Unified Forensic Investigation PDF Report Generator (ReportLab).

Generates a complete, publication-grade 14-section forensic dossier
from actual SQLite investigation records — never placeholder text.
"""

from __future__ import annotations

import json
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

from backend.config import RUNTIME_DIR

# Accent palette matching TRUEPIXEL dark-violet/cyan forensic branding
VIOLET = colors.HexColor("#7C3AED")
CYAN = colors.HexColor("#06B6D4")
SLATE_DARK = colors.HexColor("#0F172A")
SLATE_MID = colors.HexColor("#334155")
SLATE_LIGHT = colors.HexColor("#F1F5F9")
BORDER_GRAY = colors.HexColor("#CBD5E1")
GREEN = colors.HexColor("#059669")
AMBER = colors.HexColor("#D97706")
RED = colors.HexColor("#DC2626")


def _safe_img(rel_path: str | None, max_w: float = 155 * mm, max_h: float = 75 * mm) -> RLImage | None:
    if not rel_path:
        return None
    full = (RUNTIME_DIR / rel_path).resolve()
    if not full.exists():
        return None
    try:
        img = RLImage(str(full))
        iw, ih = img.imageWidth, img.imageHeight
        if iw <= 0 or ih <= 0:
            return None
        scale = min(max_w / iw, max_h / ih, 1.0)
        img.drawWidth = iw * scale
        img.drawHeight = ih * scale
        return img
    except Exception:
        return None


def _esc(text: Any) -> str:
    s = str(text if text is not None else "—")
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def generate_investigation_pdf(inv_data: dict[str, Any], out_path: Path) -> Path:
    """Build the 14-section Unified Forensic Investigation PDF Report."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"TRUEPIXEL Forensic Report - {inv_data['id']}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TPTitle", parent=styles["Heading1"], fontSize=20, textColor=SLATE_DARK, spaceAfter=2, fontName="Helvetica-Bold")
    sub_style = ParagraphStyle("TPSub", parent=styles["Normal"], fontSize=9.5, textColor=VIOLET, spaceAfter=8, fontName="Helvetica-Bold")
    h2_style = ParagraphStyle("TPH2", parent=styles["Heading2"], fontSize=11.5, textColor=SLATE_DARK, spaceBefore=10, spaceAfter=4, fontName="Helvetica-Bold")
    body_style = ParagraphStyle("TPBody", parent=styles["Normal"], fontSize=8.8, leading=12.5, textColor=SLATE_MID, spaceAfter=3)
    small_style = ParagraphStyle("TPSmall", parent=styles["Normal"], fontSize=7.8, leading=10.5, textColor=colors.HexColor("#475569"))

    story: list[Any] = []

    # Header banner
    story.append(Paragraph("TRUEPIXEL — UNIFIED FORENSIC INVESTIGATION REPORT", title_style))
    story.append(Paragraph("Don't Just Detect. Investigate. Verify. Explain.", sub_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=VIOLET, spaceAfter=8))

    # Verdict callout box
    verdict = inv_data.get("final_verdict", "Inconclusive")
    v_color = GREEN if verdict == "Likely authentic" else (RED if verdict in ("Likely manipulated", "Likely AI-generated") else AMBER)
    verdict_tbl = Table(
        [
            [
                Paragraph(f"<b>FINAL ASSESSMENT:</b> <font color='{v_color.hexval()}'><b>{_esc(verdict).upper()}</b></font>", body_style),
                Paragraph(f"<b>Investigation ID:</b> {_esc(inv_data['id'])}", body_style),
            ],
            [
                Paragraph(f"<b>Source Type:</b> {_esc(inv_data.get('source_type', 'user_upload'))}", small_style),
                Paragraph(f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", small_style),
            ],
        ],
        colWidths=[112 * mm, 66 * mm],
    )
    verdict_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SLATE_LIGHT),
        ("BOX", (0, 0), (-1, -1), 1, BORDER_GRAY),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(verdict_tbl)
    story.append(Spacer(1, 6))

    # 1 & 2. Investigation ID & Image Fingerprint
    story.append(Paragraph("1. Investigation Identity &amp; 2. Original Image Fingerprint", h2_style))
    id_rows = [
        ["Field", "Value"],
        ["Investigation ID", inv_data["id"]],
        ["Filename", inv_data["filename"]],
        ["SHA-256 Digest", inv_data["sha256"]],
        ["Perceptual Hash (dHash)", inv_data.get("perceptual_hash") or "N/A"],
        ["Format / MIME", f"{inv_data.get('image_format')} ({inv_data.get('mime_type')})"],
        ["Dimensions / Size", f"{inv_data.get('width')} × {inv_data.get('height')} px | {inv_data.get('file_size_bytes', 0):,} bytes"],
        ["Analysis Timestamp", str(inv_data.get("created_at"))],
    ]
    t = Table(id_rows, colWidths=[50 * mm, 128 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t)

    # Original image thumbnail
    orig_rl = _safe_img(inv_data.get("image_rel_path"), max_w=110 * mm, max_h=60 * mm)
    if orig_rl:
        story.append(Spacer(1, 5))
        story.append(orig_rl)

    # 3. Metadata & Provenance
    story.append(Paragraph("3. Image Metadata &amp; Provenance", h2_style))
    meta = inv_data.get("metadata") or {}
    prov = inv_data.get("provenance") or {}
    story.append(Paragraph(
        f"EXIF present: <b>{_esc(meta.get('has_exif'))}</b> ({meta.get('exif_tag_count', 0)} tags) | "
        f"Editing hints: <b>{_esc(', '.join(meta.get('editing_software_hints') or []) or 'None')}</b> | "
        f"C2PA marker: <b>{_esc(prov.get('status', 'absent'))}</b>",
        body_style,
    ))
    story.append(Paragraph(_esc(prov.get("explanation", "")), small_style))

    # 4 & 5. AI-Generated Detection (CIFAKE) & Image Manipulation Detection (CASIA 2.0)
    story.append(Paragraph("4. AI-Generated Detection (CIFAKE) &amp; 5. Image Manipulation Detection (CASIA 2.0)", h2_style))
    sb = (inv_data.get("fusion") or {}).get("score_breakdown") or {}
    det_rows = [["Detector (Independent Task)", "Domain", "P(pos) | P(neg)", "Raw Softmax", "Model Version"]]
    for d in inv_data.get("detectors") or []:
        probs = d.get("probabilities") or {}
        is_forg = d["detector_name"] == "forgery_detector"
        raw_val = probs.get("raw_tampered") if is_forg else probs.get("raw_ai_generated")
        dom_str = sb.get("casia_domain_status" if is_forg else "cifake_domain_status") or d["status"]
        if d.get("score") is not None:
            pos_s = f"{'Tp' if is_forg else 'AI'}={d['score']:.3f} | {'Au' if is_forg else 'Real'}={1.0 - d['score']:.3f}"
            raw_s = f"{raw_val:.3f}" if raw_val is not None else "—"
        else:
            pos_s = "Unavailable"
            raw_s = "—"
        task_label = "CASIA Forgery (Au vs Tp)" if is_forg else "CIFAKE AI-Gen (Real vs AI)"
        det_rows.append([task_label, dom_str, pos_s, raw_s, d.get("model_version") or "—"])
    dt = Table(det_rows, colWidths=[38 * mm, 28 * mm, 37 * mm, 19 * mm, 56 * mm])
    dt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), VIOLET),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_LIGHT]),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(dt)
    story.append(Paragraph("<i>Note: CASIA (manipulation) and CIFAKE (32×32 AI-generation) solve distinct tasks and are NEVER combined into a single probability.</i>", small_style))
    for d in inv_data.get("detectors") or []:
        story.append(Paragraph(f"<b>{_esc(d['detector_name'])}:</b> {_esc(d.get('explanation'))}", small_style))

    # 6. Forensic X-Ray (Grad-CAM + PixelDNA overlays)
    story.append(Paragraph("6. Forensic X-Ray Visualizations", h2_style))
    xray_imgs = []
    for d in inv_data.get("detectors") or []:
        if d.get("heatmap_rel_path"):
            im = _safe_img(d["heatmap_rel_path"], max_w=54 * mm, max_h=40 * mm)
            if im:
                xray_imgs.append((f"Grad-CAM Attention Map\n({d['detector_name']})", im))
    for f in inv_data.get("forensics") or []:
        if f.get("overlay_rel_path"):
            im = _safe_img(f["overlay_rel_path"], max_w=54 * mm, max_h=40 * mm)
            if im:
                xray_imgs.append((f"PixelDNA: {f['test_name']}\n({f.get('map_type', 'map')})", im))
    if xray_imgs:
        grid_data = []
        row_imgs, row_caps = [], []
        for idx, (cap, im) in enumerate(xray_imgs[:6]):
            row_imgs.append(im)
            row_caps.append(Paragraph(_esc(cap).replace("\n", "<br/>"), small_style))
            if len(row_imgs) == 3 or idx == min(len(xray_imgs), 6) - 1:
                while len(row_imgs) < 3:
                    row_imgs.append("")
                    row_caps.append("")
                grid_data.append(row_imgs)
                grid_data.append(row_caps)
                row_imgs, row_caps = [], []
        gt = Table(grid_data, colWidths=[59 * mm, 59 * mm, 59 * mm])
        gt.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("PADDING", (0, 0), (-1, -1), 3)]))
        story.append(gt)
    else:
        story.append(Paragraph("No visual overlay maps recorded.", body_style))
    story.append(Paragraph("<i>Note: Grad-CAM maps are model attention maps and PixelDNA maps are experimental anomaly indicators — NOT validated pixel-level forgery masks.</i>", small_style))

    # 7. PixelDNA Results
    story.append(Paragraph("7. PixelDNA Multi-Source Forensic Results", h2_style))
    fd_rows = [["Test", "Level", "Signal", "Summary"]]
    for f in inv_data.get("forensics") or []:
        fd_rows.append([
            f["test_name"],
            f["indicator_level"].upper(),
            f"{f['signal_score']:.2f}" if f.get("signal_score") is not None else "Info",
            Paragraph(_esc(f["summary"]), small_style),
        ])
    ft = Table(fd_rows, colWidths=[28 * mm, 22 * mm, 16 * mm, 112 * mm])
    ft.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), CYAN),
        ("TEXTCOLOR", (0, 0), (-1, 0), SLATE_DARK),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_LIGHT]),
        ("PADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(ft)

    # 8. Cross-Examination Results
    story.append(Paragraph("8. PixelDNA Cross-Examination (Robustness &amp; Stability)", h2_style))
    ces = inv_data.get("cross_exams") or []
    if ces:
        ce = ces[-1]
        story.append(Paragraph(_esc(ce["summary"]), body_style))
        loc_stab_str = f"{ce['localization_stability']:.3f}" if ce.get("localization_stability") is not None else "N/A"
        story.append(Paragraph(
            f"Consistency: <b>{ce['consistency_rate']*100:.1f}%</b> | Mean |Δp|: <b>{ce['mean_abs_delta']:.3f}</b> | "
            f"Max |Δp|: <b>{ce['max_abs_delta']:.3f}</b> | Flips: <b>{ce['prediction_flips']}</b> | "
            f"Loc. Stability: <b>{loc_stab_str}</b>",
            small_style,
        ))
        ce_rows = [["Transform", "Label", "Prob", "Δp", "Consistent", "CAM Sim"]]
        for tr in ce.get("transforms") or []:
            ce_rows.append([
                tr["name"],
                tr.get("predicted_label") or tr.get("status"),
                f"{tr['prob']:.3f}" if tr.get("prob") is not None else "—",
                f"{tr['delta_prob']:+.3f}" if tr.get("delta_prob") is not None else "—",
                "Yes" if tr.get("consistent_with_baseline") else "No",
                f"{tr['heatmap_cosine_similarity']:.3f}" if tr.get("heatmap_cosine_similarity") is not None else "—",
            ])
        cet = Table(ce_rows, colWidths=[56 * mm, 24 * mm, 18 * mm, 18 * mm, 22 * mm, 20 * mm])
        cet.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.35, BORDER_GRAY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_LIGHT]),
            ("PADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(cet)
    else:
        story.append(Paragraph("Cross-Examination has not been executed for this investigation yet.", body_style))

    # 9. Evidence DNA Graph summary
    story.append(Paragraph("9. Evidence DNA Graph Summary", h2_style))
    graph = inv_data.get("graph") or {}
    story.append(Paragraph(
        f"Live graph contains <b>{graph.get('node_count', 0)}</b> traceable evidence nodes and "
        f"<b>{graph.get('edge_count', 0)}</b> directional relationships generated from stored backend outputs.",
        body_style,
    ))

    # 10. Counterfactual Investigation
    story.append(Paragraph("10. Counterfactual Investigation (Perturbation Sensitivity)", h2_style))
    cfs = inv_data.get("counterfactuals") or []
    if cfs:
        for cf in cfs[-3:]:
            story.append(Paragraph(
                f"Method: <b>{_esc(cf['mask_method'])}</b> | Region: {_esc(cf['region'])} | "
                f"{cf['original_prob']:.3f} → {cf['masked_prob']:.3f} (Δ={cf['delta_prob']:+.3f})",
                body_style,
            ))
            story.append(Paragraph(_esc(cf["explanation"]), small_style))
    else:
        story.append(Paragraph("No counterfactual region masking experiment recorded yet.", body_style))

    # 11. Supporting & Contradictory Evidence
    fusion = inv_data.get("fusion") or {}
    story.append(Paragraph("11. Supporting &amp; Contradictory Evidence", h2_style))
    sup = fusion.get("supporting_evidence") or []
    con = fusion.get("contradictory_evidence") or []
    story.append(Paragraph("<b>Supporting:</b> " + (_esc("; ".join(f"{x['source']}: {x['detail']}" for x in sup)) or "None"), small_style))
    story.append(Paragraph("<b>Contradictory:</b> " + (_esc("; ".join(f"{x['source']}: {x['detail']}" for x in con)) or "None"), small_style))

    # 12. Uncertainty Assessment
    unc = inv_data.get("uncertainty") or {}
    story.append(Paragraph("12. Uncertainty Assessment (Uncertainty Shield)", h2_style))
    story.append(Paragraph(f"Uncertainty Level: <b>{_esc(unc.get('level', 'unknown')).upper()}</b> | Flags: <b>{unc.get('flag_count', 0)}</b>", body_style))
    for fl in unc.get("flags") or []:
        story.append(Paragraph(f"• [{_esc(fl['severity']).upper()}] <b>{_esc(fl['title'])}:</b> {_esc(fl['detail'])}", small_style))

    # 13. Limitations
    story.append(Paragraph("13. Methodological Limitations", h2_style))
    lims = [
        "No single AI classifier or signal-residual heuristic proves authenticity or forgery with certainty.",
        "Raw neural network softmax scores are not calibrated real-world probabilities.",
        "Correlated forensic signals (noise, ELA, edge) are grouped into one family to avoid double-counting.",
        "Missing EXIF metadata or absent C2PA credentials do NOT establish manipulation.",
        "Grad-CAM maps represent model attention, NOT validated pixel-level tampering boundaries.",
    ]
    for lm in lims:
        story.append(Paragraph(f"• {_esc(lm)}", small_style))

    # 14. Final Assessment
    story.append(Paragraph("14. Final Assessment &amp; Reasoning", h2_style))
    story.append(Paragraph(f"<b>Verdict: {_esc(verdict)}</b> — {_esc(fusion.get('reasoning', inv_data.get('verdict_summary', '')))}", body_style))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER_GRAY, spaceAfter=4))
    story.append(Paragraph("Generated by TRUEPIXEL Forensic Platform. All values originate from actual stored backend analyses.", small_style))

    doc.build(story)
    return out_path
