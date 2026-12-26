"""
Evidence Fusion Engine, Uncertainty Shield, and Evidence DNA Graph Builder.

Key design guarantees:
  - Primary classification answers ONE clear question:
      REAL IMAGE  |  AI-GENERATED IMAGE  |  INCONCLUSIVE
  - Primary AI-generation routing (strict domain separation):
      * High/standard resolution (min(w, h) >= 128 px): OwensLab CommFor-384 (ViT-S/16 @ 384, MIT)
      * Low resolution (max(w, h) <= 64 px): CIFAKE ResNet32 (native 32x32)
      * Otherwise / missing primary AI detector: INCONCLUSIVE (never substitutes CASIA!)
  - Image manipulation detection (CASIA V2 EfficientNet-B0) is kept COMPLETELY SEPARATE as an
    independent manipulation finding. A spliced/copy-moved real photograph is NOT automatically
    labeled AI-GENERATED IMAGE.
  - Groups correlated forensic residual signals (noise + ELA + edge) into ONE evidence family.
  - Builds the real Evidence DNA Graph directly from stored backend results.
"""

from __future__ import annotations

from typing import Any


def build_fusion_uncertainty_and_graph(
    investigation: dict[str, Any],
    detectors: list[dict[str, Any]],
    forensics: list[dict[str, Any]],
    cross_exams: list[dict[str, Any]],
    counterfactuals: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return (fusion_report, uncertainty_report, evidence_dna_graph)."""
    det_map = {d["detector_name"]: d for d in detectors}
    for_map = {f["test_name"]: f for f in forensics}

    commfor = det_map.get("commfor_ai_detector")
    forgery = det_map.get("forgery_detector")
    aigen = det_map.get("ai_generated_detector")
    latest_ce = cross_exams[-1] if cross_exams else None

    supporting: list[dict[str, Any]] = []
    contradictory: list[dict[str, Any]] = []
    neutral_notes: list[dict[str, Any]] = []
    uncertainty_flags: list[dict[str, Any]] = []
    families: list[dict[str, Any]] = []

    img_w, img_h = int(investigation.get("width", 0)), int(investigation.get("height", 0))
    min_dim = min(img_w, img_h) if img_w > 0 and img_h > 0 else 0
    max_dim = max(img_w, img_h) if img_w > 0 and img_h > 0 else 0
    aspect_ratio = max_dim / max(1, min_dim) if min_dim > 0 else 1.0

    # --- Detector availability & domain status ---
    cf_ok = bool(commfor and commfor["status"] == "completed" and commfor["score"] is not None)
    cf_score = float(commfor["score"]) if cf_ok else None
    cf_probs = (commfor or {}).get("probabilities") or {}
    cf_raw = cf_probs.get("raw_ai_generated")

    ai_ok = bool(aigen and aigen["status"] == "completed" and aigen["score"] is not None)
    ai_score = float(aigen["score"]) if ai_ok else None
    ai_probs = (aigen or {}).get("probabilities") or {}
    ai_raw = ai_probs.get("raw_ai_generated")

    forg_ok = bool(forgery and forgery["status"] == "completed" and forgery["score"] is not None)
    forg_score = float(forgery["score"]) if forg_ok else None
    forg_label = forgery["predicted_label"] if forg_ok else "unavailable"
    forg_probs = (forgery or {}).get("probabilities") or {}
    forg_raw = forg_probs.get("raw_tampered")

    # Domain eligibility flags
    commfor_in_domain = cf_ok and min_dim >= 128
    commfor_caution_upscale = commfor_in_domain and min_dim < 384
    commfor_center_crop_note = commfor_in_domain and aspect_ratio >= 1.75
    commfor_domain_status = (
        "unavailable" if not cf_ok
        else ("out_of_domain_upscaled" if min_dim < 128
              else ("caution_upscaled" if commfor_caution_upscale
                    else ("in_domain_center_crop_note" if commfor_center_crop_note else "in_domain")))
    )

    cifake_in_domain = ai_ok and max_dim <= 64
    cifake_downscaled = ai_ok and max_dim > 64
    cifake_domain_status = "unavailable" if not ai_ok else ("out_of_domain_downscaled" if cifake_downscaled else "in_domain")

    casia_upscaled_ood = forg_ok and max_dim <= 64
    casia_aspect_shift = forg_ok and not casia_upscaled_ood and aspect_ratio >= 1.75
    casia_domain_status = (
        "unavailable" if not forg_ok
        else ("out_of_domain_upscaled" if casia_upscaled_ood
              else ("aspect_ratio_shift" if casia_aspect_shift else "in_domain"))
    )

    # --- Family A: Primary High-Res AI-Generated Detector (CommFor-384) ---
    if cf_ok:
        cf_stance = (
            "out_of_domain" if not commfor_in_domain
            else ("ai_generated" if cf_score >= 0.65 else ("real" if cf_score <= 0.35 else "borderline"))
        )
        raw_txt = f" (raw sigmoid={cf_raw:.3f})" if cf_raw is not None else ""
        families.append({
            "family": "Primary AI-Generated Detector (CommFor-384)",
            "weight_role": "primary_ai_detector" if commfor_in_domain else "out_of_domain_informational",
            "status": "completed",
            "domain_status": commfor_domain_status,
            "stance": cf_stance,
            "raw_score": round(cf_score, 4),
            "model_version": commfor["model_version"],
            "note": (
                f"OUT OF DOMAIN ({img_w}×{img_h} px < 128 px short edge). Deferred to CIFAKE for tiny inputs."
                if not commfor_in_domain
                else f"Val-Platt P(AI)={cf_score:.3f}{raw_txt} — 3-zone band: ≤0.35 Real | 0.35–0.65 Inconclusive | ≥0.65 AI-Generated."
            ),
        })
        if commfor_caution_upscale:
            uncertainty_flags.append({
                "code": "commfor_upscale_caution",
                "severity": "low",
                "title": "Minor Upscaling for CommFor-384",
                "detail": f"Short edge ({min_dim} px) is below 384 px; upscaling to 440 px can slightly increase false-positive risk.",
            })
        if commfor_center_crop_note:
            uncertainty_flags.append({
                "code": "commfor_center_crop_note",
                "severity": "low",
                "title": "Aspect Ratio — Center Crop Applied",
                "detail": f"Image ({img_w}×{img_h}, ratio {aspect_ratio:.2f}:1) was center-cropped to 384×384 after resizing short edge to 440 px; outer margins are not inspected.",
            })
        if commfor_in_domain and cf_stance == "borderline":
            uncertainty_flags.append({
                "code": "borderline_commfor_score",
                "severity": "medium",
                "title": "Borderline AI-Generation Score",
                "detail": f"CommFor-384 returned val-Platt P(AI)={cf_score:.3f} inside the 0.35–0.65 uncertainty band.",
            })

    # --- Family B: Secondary / Low-Res Reference AI-Generated Detector (CIFAKE 32x32) ---
    if ai_ok:
        ai_stance = (
            "out_of_domain" if cifake_downscaled
            else ("ai_generated" if ai_score >= 0.65 else ("real" if ai_score <= 0.35 else "borderline"))
        )
        families.append({
            "family": "Secondary Reference AI Detector (CIFAKE 32×32)",
            "weight_role": "primary_ai_detector" if cifake_in_domain else "secondary_reference_ood",
            "status": "completed",
            "domain_status": cifake_domain_status,
            "stance": ai_stance,
            "raw_score": round(ai_score, 4),
            "model_version": aigen["model_version"],
            "note": (
                f"OUT OF DOMAIN ({img_w}×{img_h} px downscaled to 32×32). Reference only — excluded from high-res verdict."
                if cifake_downscaled
                else f"In-domain 32×32 input: val-calibrated P(AI)={ai_score:.3f}" + (f" (raw={ai_raw:.3f})." if ai_raw is not None else ".")
            ),
        })
        if cifake_in_domain and ai_stance == "borderline":
            uncertainty_flags.append({
                "code": "borderline_cifake_score",
                "severity": "medium",
                "title": "Borderline CIFAKE 32×32 Score",
                "detail": f"CIFAKE returned P(AI)={ai_score:.3f} inside the 0.35–0.65 uncertainty band.",
            })
        if cifake_downscaled and not commfor_in_domain:
            uncertainty_flags.append({
                "code": "cifake_resolution_mismatch",
                "severity": "medium",
                "title": "CIFAKE 32×32 Out-of-Domain (Downscaled)",
                "detail": f"Input ({img_w}×{img_h} px) was downscaled to 32×32 px for CIFAKE and excluded from automated verdict.",
            })

    # --- Family C: Separate Manipulation Detector (CASIA 2.0 — NOT merged with AI-gen!) ---
    manipulation_status = "unavailable"
    manipulation_summary = "CASIA V2 manipulation detector is unavailable."
    if forg_ok:
        if casia_upscaled_ood:
            manipulation_status = "out_of_domain"
            manipulation_summary = f"Out of domain for tiny {img_w}×{img_h} px input (upscaled to 224×224)."
        elif forg_score >= 0.65:
            manipulation_status = "tampered"
            manipulation_summary = f"Possible image manipulation detected (CASIA V2 val-calibrated P(tampered)={forg_score:.3f})."
        elif forg_score <= 0.35:
            manipulation_status = "authentic"
            manipulation_summary = f"No strong splicing/copy-move indicator (CASIA V2 val-calibrated P(tampered)={forg_score:.3f})."
        else:
            manipulation_status = "borderline"
            manipulation_summary = f"Borderline manipulation score (CASIA V2 P(tampered)={forg_score:.3f}, 0.35–0.65 band)."

        families.append({
            "family": "Image Manipulation Detector (CASIA 2.0 — Separate Task)",
            "weight_role": "independent_manipulation_detector",
            "status": "completed",
            "domain_status": casia_domain_status,
            "stance": manipulation_status,
            "raw_score": round(forg_score, 4),
            "model_version": forgery["model_version"],
            "note": manipulation_summary + (f" (raw softmax={forg_raw:.3f})" if forg_raw is not None else ""),
        })
        if casia_aspect_shift:
            uncertainty_flags.append({
                "code": "casia_aspect_ratio_shift",
                "severity": "low",
                "title": "CASIA Aspect-Ratio Shift",
                "detail": f"Input ({img_w}×{img_h}, ratio {aspect_ratio:.2f}:1) was resized to 224×224 (CASIA training photos are mostly 1.5:1 landscape).",
            })
        if manipulation_status == "tampered":
            uncertainty_flags.append({
                "code": "separate_manipulation_finding",
                "severity": "medium",
                "title": "Separate Manipulation Signal (CASIA V2)",
                "detail": f"CASIA V2 flagged potential editing/splicing (P(tampered)={forg_score:.3f}). This is separate from AI-generation origin.",
            })
    else:
        uncertainty_flags.append({
            "code": "forgery_detector_unavailable",
            "severity": "low",
            "title": "Manipulation Detector Unavailable",
            "detail": (forgery or {}).get("explanation") or "CASIA V2 checkpoint unavailable.",
        })

    # --- Family D: Correlated Signal-Residual Forensics (collapsed to prevent triple counting) ---
    residual_tests = [for_map[k] for k in ("noise", "compression_ela", "edge") if k in for_map and for_map[k]["signal_score"] is not None]
    if residual_tests:
        scores = [float(t["signal_score"]) for t in residual_tests]
        collapsed_res = 0.55 * max(scores) + 0.45 * (sum(scores) / len(scores))
        res_stance = "anomalous" if collapsed_res >= 0.60 else ("low_anomaly" if collapsed_res <= 0.32 else "moderate_anomaly")
        families.append({
            "family": "Signal-Residual Forensics (Noise + ELA + Edge — collapsed)",
            "weight_role": "corroborating_signal_family",
            "status": "completed",
            "stance": res_stance,
            "raw_score": round(collapsed_res, 4),
            "correlated_group": [t["test_name"] for t in residual_tests],
            "note": "Grouped together so correlated high-frequency / JPEG edge residuals are not triple-counted.",
        })
    else:
        collapsed_res = None

    # --- Family E: Structural Copy-Move (ORB) ---
    cm = for_map.get("copy_move")
    cm_score = float(cm["signal_score"]) if (cm and cm["signal_score"] is not None) else None
    if cm_score is not None:
        cm_stance = "duplication_detected" if cm_score >= 0.55 else "no_strong_duplication"
        families.append({
            "family": "Structural Copy-Move Analysis (ORB)",
            "weight_role": "corroborating_structural_signal",
            "status": "completed",
            "stance": cm_stance,
            "raw_score": round(cm_score, 4),
            "note": cm["summary"],
        })

    # --- Family F: Metadata & Provenance ---
    meta = for_map.get("metadata")
    meta_score = float(meta["signal_score"]) if (meta and meta["signal_score"] is not None) else None
    if meta:
        families.append({
            "family": "Metadata & Provenance",
            "weight_role": "contextual_only",
            "status": "completed",
            "stance": meta["indicator_level"],
            "raw_score": round(meta_score, 4) if meta_score is not None else None,
            "note": meta["summary"],
        })

    # Standard caveats
    if investigation.get("image_format", "").upper() == "JPEG":
        uncertainty_flags.append({
            "code": "jpeg_recall_caveat",
            "severity": "low",
            "title": "JPEG Compression Caveat",
            "detail": "Heavy JPEG compression lowers raw CommFor-384 logits (reduces AI recall on some generators like Imagen3/CommunityAI while keeping FPR near 0% and AUC 0.964–0.986).",
        })
    elif investigation.get("image_format", "").upper() in {"PNG", "BMP", "TIFF"}:
        uncertainty_flags.append({
            "code": "lossless_ela_caveat",
            "severity": "low",
            "title": "Lossless Format Limits ELA",
            "detail": f"Source format is {investigation.get('image_format')}; Error Level Analysis cannot measure prior JPEG compression history.",
        })

    if min_dim < 160 and min_dim > 0:
        uncertainty_flags.append({
            "code": "low_resolution",
            "severity": "medium",
            "title": "Low Resolution Input",
            "detail": f"Image dimensions ({img_w}×{img_h}) are small; noise, ELA, and high-res detectors lose reliability.",
        })

    uncertainty_flags.append({
        "code": "no_validated_pixel_localization",
        "severity": "low",
        "title": "No Pixel-Level Ground-Truth Localization",
        "detail": "Heatmaps are model attention maps (Grad-CAM) or experimental anomaly indicators — not validated pixel-level forgery masks.",
    })

    if latest_ce:
        if latest_ce["stability_score"] < 0.65:
            uncertainty_flags.append({
                "code": "unstable_under_cross_exam",
                "severity": "high",
                "title": "Unstable Under Cross-Examination",
                "detail": f"Stability score {latest_ce['stability_score']:.3f} with {latest_ce['prediction_flips']} flip(s) under controlled perturbations.",
            })
        elif latest_ce["prediction_flips"] > 0:
            uncertainty_flags.append({
                "code": "partial_cross_exam_flips",
                "severity": "medium",
                "title": "Minor Perturbation Sensitivity",
                "detail": f"{latest_ce['prediction_flips']} transform(s) flipped the detector prediction during cross-examination.",
            })

    # =========================================================================
    # PRIMARY CLASSIFICATION: STRICTLY REAL IMAGE | AI-GENERATED IMAGE | INCONCLUSIVE
    # NEVER merges incompatible CASIA manipulation score with AI-gen probability!
    # =========================================================================
    primary_ai_detector_name = None
    primary_ai_model_version = None
    primary_ai_score = None
    primary_ai_raw_score = None

    if commfor_in_domain:
        primary_ai_detector_name = "commfor_ai_detector"
        primary_ai_model_version = commfor["model_version"]
        primary_ai_score = cf_score
        primary_ai_raw_score = cf_raw
        raw_str = f" (raw sigmoid={cf_raw:.3f})" if cf_raw is not None else ""
        manip_tail = (
            f" Separate manipulation check (CASIA V2): possible editing detected (P(tampered)={forg_score:.3f})."
            if manipulation_status == "tampered"
            else (
                f" Separate manipulation check (CASIA V2): no strong editing indicator (P(tampered)={forg_score:.3f})."
                if manipulation_status == "authentic"
                else ""
            )
        )
        if cf_score >= 0.65:
            verdict = "AI-GENERATED IMAGE"
            reasoning = (
                f"CommFor-384 (primary high-res AI detector) returned val-Platt AI-generated score "
                f"{cf_score:.3f}{raw_str} (≥ 0.65 threshold).{manip_tail}"
            )
        elif cf_score <= 0.35:
            verdict = "REAL IMAGE"
            reasoning = (
                f"CommFor-384 (primary high-res AI detector) returned low val-Platt AI-generated score "
                f"{cf_score:.3f}{raw_str} (≤ 0.35 threshold; {1.0 - cf_score:.3f} real).{manip_tail}"
            )
        else:
            verdict = "INCONCLUSIVE"
            reasoning = (
                f"CommFor-384 returned a borderline val-Platt AI-generated score {cf_score:.3f}{raw_str} "
                f"inside the 0.35–0.65 uncertainty band (possible graphic/poster, heavy compression, or ambiguous synthesis).{manip_tail}"
            )
    elif cifake_in_domain:
        primary_ai_detector_name = "ai_generated_detector"
        primary_ai_model_version = aigen["model_version"]
        primary_ai_score = ai_score
        primary_ai_raw_score = ai_raw
        if ai_score >= 0.65:
            verdict = "AI-GENERATED IMAGE"
            reasoning = (
                f"Native 32×32 image routed to CIFAKE ResNet32: val-calibrated P(AI)={ai_score:.3f} "
                "(≥ 0.65 threshold). CommFor-384 and CASIA V2 are out-of-domain for tiny 32×32 inputs."
            )
        elif ai_score <= 0.35:
            verdict = "REAL IMAGE"
            reasoning = (
                f"Native 32×32 image routed to CIFAKE ResNet32: val-calibrated P(AI)={ai_score:.3f} "
                f"(≤ 0.35 threshold; {1.0 - ai_score:.3f} real). CommFor-384 and CASIA V2 are out-of-domain for tiny 32×32 inputs."
            )
        else:
            verdict = "INCONCLUSIVE"
            reasoning = f"Native 32×32 CIFAKE ResNet32 returned a borderline score P(AI)={ai_score:.3f} (0.35–0.65 band)."
    elif not cf_ok and not cifake_in_domain:
        verdict = "INCONCLUSIVE"
        reasoning = (
            f"Primary high-res AI detector (CommFor-384) is unavailable and CIFAKE 32×32 is out-of-domain "
            f"for {img_w}×{img_h} px. CASIA V2 manipulation detection is never substituted for AI-generation detection."
        )
        uncertainty_flags.append({
            "code": "primary_ai_detector_unavailable",
            "severity": "high",
            "title": "Primary AI Detector Unavailable",
            "detail": (commfor or {}).get("explanation") or "CommFor-384 weights are not loaded.",
        })
    else:
        verdict = "INCONCLUSIVE"
        reasoning = (
            f"Image resolution ({img_w}×{img_h} px) sits between CIFAKE's native 32×32 domain (≤64 px) and "
            "CommFor-384's supported range (≥128 px short edge). Returning INCONCLUSIVE rather than guessing."
        )

    # Polarity relative to AI-generated vs Real primary verdict
    def _ai_pol(indicates_ai: bool) -> str:
        if verdict == "AI-GENERATED IMAGE":
            return "supporting" if indicates_ai else "contradictory"
        if verdict == "REAL IMAGE":
            return "contradictory" if indicates_ai else "supporting"
        return "neutral"

    if cf_ok:
        if not commfor_in_domain:
            neutral_notes.append({"source": "CommFor-384 (Primary AI)", "detail": f"OUT OF DOMAIN ({img_w}×{img_h} px): score {cf_score:.3f} excluded.", "polarity": "neutral"})
        else:
            pol = _ai_pol(cf_score >= 0.5)
            item = {"source": "CommFor-384 (Primary AI)", "detail": f"Val-Platt P(AI)={cf_score:.3f}" + (f" (raw={cf_raw:.3f})" if cf_raw is not None else ""), "polarity": pol}
            (supporting if pol == "supporting" else contradictory if pol == "contradictory" else neutral_notes).append(item)

    if ai_ok:
        if cifake_downscaled:
            neutral_notes.append({"source": "CIFAKE 32×32 (Secondary Ref.)", "detail": f"OUT OF DOMAIN ({img_w}×{img_h} → 32×32; excluded from verdict): raw output {ai_score:.3f}", "polarity": "neutral"})
        else:
            pol = _ai_pol(ai_score >= 0.5)
            item = {"source": "CIFAKE 32×32 (In-Domain)", "detail": f"Val-calibrated P(AI)={ai_score:.3f}", "polarity": pol}
            (supporting if pol == "supporting" else contradictory if pol == "contradictory" else neutral_notes).append(item)

    if forg_ok:
        neutral_notes.append({
            "source": "CASIA V2 (Separate Manipulation Check)",
            "detail": f"{manipulation_status.upper()}: P(tampered)={forg_score:.3f}. Reported separately from AI-generation verdict.",
            "polarity": "neutral",
        })

    if collapsed_res is not None:
        neutral_notes.append({"source": "PixelDNA Signal-Residual Family", "detail": f"Experimental indicator {collapsed_res:.3f} (noise/ELA/edge grouped)", "polarity": "neutral"})
    if cm_score is not None and cm_score >= 0.45:
        neutral_notes.append({"source": "PixelDNA Copy-Move (ORB)", "detail": cm["summary"], "polarity": "neutral"})

    if latest_ce:
        if latest_ce["stability_score"] >= 0.75:
            supporting.append({"source": "Cross-Examination Stability", "detail": f"Stable ({latest_ce['stability_score']:.3f}) across controlled transforms.", "polarity": "supporting"})
        elif latest_ce["stability_score"] < 0.65:
            contradictory.append({"source": "Cross-Examination Stability", "detail": f"Low stability ({latest_ce['stability_score']:.3f}, {latest_ce['prediction_flips']} flip(s)).", "polarity": "contradictory"})

    high_flags = sum(1 for u in uncertainty_flags if u["severity"] == "high")
    med_flags = sum(1 for u in uncertainty_flags if u["severity"] == "medium")
    uncertainty_level = "high" if high_flags > 0 or verdict == "INCONCLUSIVE" else ("moderate" if med_flags > 0 else "low")

    score_breakdown = {
        "primary_ai_detector": primary_ai_detector_name,
        "primary_ai_model_version": primary_ai_model_version,
        "primary_ai_score": round(primary_ai_score, 4) if primary_ai_score is not None else None,
        "primary_ai_raw_score": round(primary_ai_raw_score, 4) if primary_ai_raw_score is not None else None,
        "commfor_ai_score": round(cf_score, 4) if cf_ok else None,
        "commfor_raw_score": round(cf_raw, 4) if cf_raw is not None else None,
        "commfor_domain_status": commfor_domain_status,
        "cifake_ai_generated_prob": round(ai_score, 4) if ai_ok else None,
        "cifake_real_prob": round(1.0 - ai_score, 4) if ai_ok else None,
        "cifake_domain_status": cifake_domain_status,
        "casia_tampered_prob": round(forg_score, 4) if forg_ok else None,
        "casia_authentic_prob": round(1.0 - forg_score, 4) if forg_ok else None,
        "casia_domain_status": casia_domain_status,
        "manipulation_status": manipulation_status,
        "pixel_dna_residual_score": round(collapsed_res, 4) if collapsed_res is not None else None,
        "copy_move_score": round(cm_score, 4) if cm_score is not None else None,
    }

    fusion = {
        "final_verdict": verdict,
        "reasoning": reasoning,
        "manipulation_finding": {
            "status": manipulation_status,
            "score": round(forg_score, 4) if forg_ok else None,
            "domain_status": casia_domain_status,
            "model_version": forgery.get("model_version") if forg_ok else None,
            "summary": manipulation_summary,
        },
        "score_breakdown": score_breakdown,
        "evidence_families": families,
        "supporting_evidence": supporting,
        "contradictory_evidence": contradictory,
        "neutral_notes": neutral_notes,
        "probability_policy": (
            "Primary verdict (REAL IMAGE / AI-GENERATED IMAGE / INCONCLUSIVE) comes strictly from the in-domain AI detector "
            "(CommFor-384 for ≥128 px short edge; CIFAKE ResNet32 for ≤64 px). CASIA V2 manipulation detection is reported "
            "separately and never merged into or substituted for AI-generation probability."
        ),
    }

    uncertainty = {
        "level": uncertainty_level,
        "is_inconclusive": verdict == "INCONCLUSIVE",
        "flag_count": len(uncertainty_flags),
        "flags": uncertainty_flags,
        "recommendation": (
            "Manual forensic review recommended before drawing conclusions."
            if uncertainty_level in {"high", "moderate"}
            else "Primary AI-generation evidence is consistent within tested domain limits; note that no single tool establishes absolute provenance."
        ),
    }

    # --- BUILD EVIDENCE DNA GRAPH FROM LIVE BACKEND RESULTS ---
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def add_node(nid: str, label: str, ntype: str, x: int, y: int, source: str, result: str, polarity: str, limitations: str, version: str = "pixel-dna-1.0", region: dict | None = None, score: float | None = None):
        nodes.append({
            "id": nid,
            "label": label,
            "type": ntype,
            "x": x,
            "y": y,
            "data": {
                "evidence_source": source,
                "detection_result": result,
                "related_region": region,
                "polarity": polarity,
                "limitations": limitations,
                "model_version": version,
                "score": score,
            },
        })

    def add_edge(src: str, tgt: str, relation: str, polarity: str):
        edges.append({"id": f"{src}->{tgt}", "source": src, "target": tgt, "label": relation, "polarity": polarity})

    add_node(
        "img_root",
        investigation.get("filename", "Uploaded Image")[:28],
        "image",
        60,
        290,
        "Original Upload",
        f"SHA-256: {investigation.get('sha256', '')[:12]}… ({img_w}×{img_h})",
        "neutral",
        "Hash confirms byte integrity after upload only.",
        "ingestion-1.0",
    )

    if commfor:
        cp = _ai_pol(cf_score >= 0.5) if commfor_in_domain else "warning"
        add_node(
            "det_commfor",
            "CommFor-384 (Primary AI)",
            "detector",
            340,
            90,
            "OwensLab CommFor-384 (CVPR 2025)",
            f"P(AI)={cf_score:.3f} ({commfor['predicted_label']})" if cf_ok else "Unavailable",
            cp,
            "; ".join((commfor.get("limitations") or [])[:2]),
            commfor.get("model_version", "unavailable"),
            score=round(cf_score, 4) if cf_ok else None,
        )
        add_edge("img_root", "det_commfor", "analyzed by", "neutral")
        add_edge("det_commfor", "fusion_verdict", "primary AI" if commfor_in_domain else "OOD excluded", cp)

    if aigen:
        ap = _ai_pol(ai_score >= 0.5) if cifake_in_domain else "neutral"
        add_node(
            "det_aigen",
            "CIFAKE 32×32 (Ref.)",
            "detector",
            340,
            230,
            "CIFAKE 32×32 Classifier",
            f"P(AI)={ai_score:.3f} ({'in-domain' if cifake_in_domain else 'OOD downscaled'})" if ai_ok else "Unavailable",
            ap,
            "; ".join((aigen.get("limitations") or [])[:2]),
            aigen.get("model_version", "unavailable"),
            score=round(ai_score, 4) if ai_ok else None,
        )
        add_edge("img_root", "det_aigen", "reference check", "neutral")
        add_edge("det_aigen", "fusion_verdict", "primary (32×32)" if cifake_in_domain else "OOD ref only", ap)

    if forgery:
        add_node(
            "det_forgery",
            "CASIA V2 (Manipulation)",
            "detector",
            340,
            370,
            "CASIA 2.0 Classifier (Separate Task)",
            f"{manipulation_status} ({forg_score:.3f})" if forg_ok else "Unavailable",
            "warning" if manipulation_status == "tampered" else "neutral",
            "Detects splicing/copy-move editing — NEVER merged into AI-generation verdict.",
            forgery.get("model_version", "unknown"),
            score=round(forg_score, 4) if forg_ok else None,
        )
        add_edge("img_root", "det_forgery", "manipulation check", "neutral")
        add_edge("det_forgery", "fusion_verdict", "separate finding", "neutral")

    add_node(
        "fam_residual",
        "Signal-Residual Group",
        "family",
        340,
        500,
        "Correlated Residual Family",
        f"Collapsed score: {collapsed_res:.3f}" if collapsed_res is not None else "N/A",
        "neutral",
        "Noise, ELA, and Edge share high-frequency dependencies; grouped to prevent double-counting.",
        "fusion-group-1.0",
        score=round(collapsed_res, 4) if collapsed_res is not None else None,
    )
    add_edge("fam_residual", "fusion_verdict", "context", "neutral")

    y_cursor = 560
    region_idx = 0
    for f in forensics:
        nid = f"dna_{f['test_name']}"
        sc = f.get("signal_score")
        add_node(
            nid,
            f"PixelDNA: {f['test_name'].replace('_', ' ').title()}",
            "forensic",
            60,
            y_cursor,
            f"PixelDNA.{f['test_name']}",
            f"{f['indicator_level'].upper()}" + (f" ({sc:.2f})" if sc is not None else ""),
            "neutral",
            "; ".join((f.get("limitations") or [])[:2]),
            "pixel-dna-1.0",
            region=(f.get("suspicious_regions") or [None])[0],
            score=round(float(sc), 4) if sc is not None else None,
        )
        add_edge("img_root", nid, "inspected by", "neutral")
        if f["test_name"] in ("noise", "compression_ela", "edge"):
            add_edge(nid, "fam_residual", "grouped", "neutral")
        else:
            add_edge(nid, "fusion_verdict", "context", "neutral")

        regs = f.get("suspicious_regions") or []
        if regs and region_idx < 3:
            r0 = regs[0]
            rnid = f"reg_{f['test_name']}"
            add_node(
                rnid,
                f"Anomaly Region ({f['test_name']})",
                "region",
                620,
                140 + region_idx * 130,
                f"PixelDNA.{f['test_name']}",
                f"x={r0['x']:.2f}, y={r0['y']:.2f}, {r0['w']:.2f}×{r0['h']:.2f}",
                "warning",
                "Heuristic anomaly region, NOT a validated ground-truth forgery mask.",
                "pixel-dna-1.0",
                region=r0,
                score=r0.get("peak_intensity"),
            )
            add_edge(nid, rnid, "flagged region", "warning")
            region_idx += 1
        y_cursor += 92

    if latest_ce:
        cp = "supporting" if latest_ce["stability_score"] >= 0.75 else ("contradictory" if latest_ce["stability_score"] < 0.65 else "warning")
        add_node(
            "exp_crossexam",
            "Cross-Examination Lab",
            "experiment",
            620,
            540,
            "PixelDNA Cross-Exam",
            f"Stability {latest_ce['stability_score']:.3f} ({latest_ce['prediction_flips']} flips)",
            cp,
            "Stable predictions do not prove authenticity; unstable predictions do not prove forgery.",
            latest_ce.get("model_version", "unknown"),
            score=latest_ce["stability_score"],
        )
        add_edge("det_forgery" if forgery else "img_root", "exp_crossexam", "challenged by", cp)
        add_edge("exp_crossexam", "fusion_verdict", cp, cp)

    if counterfactuals:
        cf = counterfactuals[-1]
        add_node(
            "exp_counterfactual",
            "Counterfactual Test",
            "experiment",
            620,
            660,
            "Perturbation Analysis",
            f"Δp = {cf['delta_prob']:+.3f} ({cf['mask_method']})",
            "warning" if abs(cf["delta_prob"]) >= 0.12 else "neutral",
            "Perturbation sensitivity only, NOT proof of tampering in the masked region.",
            "counterfactual-1.0",
            region=cf.get("region"),
            score=round(abs(cf["delta_prob"]), 4),
        )
        add_edge("det_forgery" if forgery else "img_root", "exp_counterfactual", "probed via masking", "neutral")
        add_edge("exp_counterfactual", "fusion_verdict", "sensitivity info", "neutral")

    vp = "supporting" if verdict == "REAL IMAGE" else ("contradictory" if verdict == "AI-GENERATED IMAGE" else "warning")
    add_node(
        "fusion_verdict",
        f"Verdict: {verdict}",
        "verdict",
        900,
        300,
        "Evidence Fusion Engine",
        reasoning[:140] + ("…" if len(reasoning) > 140 else ""),
        vp,
        f"Uncertainty level: {uncertainty_level.upper()} ({len(uncertainty_flags)} flag(s)).",
        "fusion-2.0",
    )

    graph = {
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "generated_from": "live_backend_results",
    }

    return fusion, uncertainty, graph
