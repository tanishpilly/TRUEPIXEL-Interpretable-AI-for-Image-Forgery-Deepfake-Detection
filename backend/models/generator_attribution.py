"""
TRUEPIXEL V2 — AI Image Generator Attribution Service.

Uses verified Apache-2.0 pretrained ViT classifier:
  NYUAD-ComNets/NYUAD_AI-generated_images_detector
  Architecture: ViTForImageClassification (google/vit-base-patch16-224-in21k)
  Exact id2label: {0: 'dalle', 1: 'real', 2: 'sd'}

Separate forensic task from:
  - AI-generated binary detection (CommFor-384 / CIFAKE)
  - Traditional image manipulation detection (CASIA V2)

Returns UNKNOWN / INCONCLUSIVE when model confidence is low or when metadata
hints reference unsupported generators (e.g., FLUX, Google Imagen, Midjourney).
"""

from __future__ import annotations

import gc
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from backend.config import (
    ENABLE_ONNX_SUBPROCESS_V2,
    ENABLE_V2_LAZY_MODELS,
    GEN_ATTRIBUTION_REPO,
    MAX_RSS_MB,
    ONNX_PROTO_DIR,
)
from backend.forensic.provenance import verify_synthid_availability
from backend.models.onnx_subprocess_runner import run_onnx_isolated
from backend.runtime_metrics import get_runtime_memory_mb, memory_pressure_exceeded

SUPPORTED_GENERATOR_LABELS = {
    "dalle": "OpenAI DALL-E",
    "sd": "Stable Diffusion",
    "real": "Real / Non-Synthetic (Model Class)",
}

UNSUPPORTED_GENERATORS = [
    "Google Gemini / Veo / Imagen (not represented in NYUAD-ComNets checkpoint)",
    "Midjourney (not represented in NYUAD-ComNets checkpoint)",
    "FLUX (not represented in NYUAD-ComNets checkpoint)",
    "Adobe Firefly / Ideogram / Sora / Grok / newer proprietary models",
]

METADATA_GENERATOR_MAP = {
    "dall-e": "OpenAI DALL-E",
    "dalle": "OpenAI DALL-E",
    "openai": "OpenAI DALL-E",
    "gpt-image": "OpenAI DALL-E / GPT-Image",
    "stable diffusion": "Stable Diffusion",
    "automatic1111": "Stable Diffusion",
    "comfyui": "Stable Diffusion / FLUX (workflow metadata)",
    "invokeai": "Stable Diffusion",
    "fooocus": "Stable Diffusion",
    "midjourney": "Midjourney",
    "gemini": "Google Gemini",
    "veo": "Google Veo",
    "imagen": "Google Imagen",
    "synthid": "Google SynthID / Gemini",
    "flux": "FLUX",
    "firefly": "Adobe Firefly",
    "ideogram": "Ideogram",
    "sora": "OpenAI Sora",
    "runway": "Runway",
    "kling": "Kling AI",
    "grok": "xAI Grok",
    "leonardo": "Leonardo AI",
}

UNSUPPORTED_HINT_KEYWORDS = (
    "Midjourney",
    "Google Gemini",
    "Google Veo",
    "Google Imagen",
    "Google SynthID / Gemini",
    "FLUX",
    "Adobe Firefly",
    "Ideogram",
    "OpenAI Sora",
    "Runway",
    "Kling AI",
    "xAI Grok",
    "Leonardo AI",
    "OpenAI DALL-E / GPT-Image",
)

CONFIDENCE_THRESHOLD = 0.62


class GeneratorAttributionDetector:
    """Lazy-loaded singleton wrapper for pretrained generator-origin attribution."""

    def __init__(self, repo_id: str = GEN_ATTRIBUTION_REPO) -> None:
        self.repo_id = repo_id
        self.version = f"nyuad-vit-base-attr-v1 ({repo_id})"
        self.device: Any = "cpu"
        self.processor = None
        self.onnx_fp32_path = ONNX_PROTO_DIR / "nyuad_fp32.onnx"
        self.model = None
        self.id2label: dict[int, str] = {0: "dalle", 1: "real", 2: "sd"}
        self.loaded = False
        self.load_error: str | None = None
        self.last_status = "unloaded_lazy"

    def unload(self) -> bool:
        """Release cached weights from RAM to reclaim memory on constrained hosts."""
        was_loaded = self.loaded or self.model is not None
        self.model = None
        self.processor = None
        self.loaded = False
        self.last_status = "disabled" if not ENABLE_V2_LAZY_MODELS else "unloaded_lazy"
        gc.collect()
        return was_loaded

    def ensure_loaded(self) -> bool:
        if self.loaded and self.model is not None and self.processor is not None:
            return True
        if ENABLE_ONNX_SUBPROCESS_V2 and not self.onnx_fp32_path.exists():
            self.load_error = (
                f"FP32 ONNX generator attribution artifact missing at '{self.onnx_fp32_path}'. "
                "Verify TRUEPIXEL_ONNX_DIR contains nyuad_fp32.onnx and nyuad_fp32.data."
            )
            self.last_status = "error"
            return False
        if not ENABLE_V2_LAZY_MODELS:
            self.load_error = (
                "Pretrained generator attribution model is currently unavailable in this runtime "
                "(memory-gated via TRUEPIXEL_ENABLE_V2_MODELS=0 and FP32 ONNX subprocess disabled)."
            )
            self.last_status = "disabled_resource_limit"
            return False
        over, rss = memory_pressure_exceeded(MAX_RSS_MB, head_room_mb=450)
        if over:
            self.load_error = (
                f"Skipped loading '{self.repo_id}' to avoid OOM: current RSS {rss} MiB "
                f"exceeds safe headroom under TRUEPIXEL_MAX_RSS_MB={MAX_RSS_MB}."
            )
            self.last_status = "disabled_resource_limit"
            return False
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification, ViTImageProcessor

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.last_status = "loading"
            try:
                self.processor = AutoImageProcessor.from_pretrained(self.repo_id)
            except Exception:
                # Legacy Hugging Face repos declare "ViTFeatureExtractor" instead of "ViTImageProcessor"
                self.processor = ViTImageProcessor.from_pretrained(self.repo_id)
            model = AutoModelForImageClassification.from_pretrained(self.repo_id)
            model.to(self.device)
            model.eval()
            self.model = model
            if getattr(model.config, "id2label", None):
                self.id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
            self.loaded = True
            self.load_error = None
            self.last_status = "ready"
            return True
        except Exception as exc:
            self.loaded = False
            self.model = None
            self.processor = None
            self.load_error = f"Failed to load generator attribution model '{self.repo_id}': {exc}"
            self.last_status = "error"
            return False

    def metadata_dict(self) -> dict[str, Any]:
        onnx_ready = bool(ENABLE_ONNX_SUBPROCESS_V2 and self.onnx_fp32_path.exists())
        inf_status = (
            "inference_ready"
            if (self.loaded or onnx_ready)
            else (
                "failed_to_load"
                if self.last_status == "error"
                else ("disabled_resource_limit" if not ENABLE_V2_LAZY_MODELS else self.last_status)
            )
        )
        return {
            "id": "generator_attribution",
            "model_name": "NYUAD AI Generator Attribution (ViT-Base)",
            "task": "image_generator_attribution",
            "modality": "image",
            "role": "generator_attribution_onnx_subprocess" if onnx_ready else "generator_attribution_lazy",
            "architecture": "ViTForImageClassification (FP32 ONNX isolated subprocess)" if onnx_ready else "ViTForImageClassification (vit-base-patch16-224-in21k)",
            "version": self.version,
            "weight_source": f"https://huggingface.co/{self.repo_id}",
            "license": "Apache-2.0",
            "supported_formats": ["JPEG", "PNG", "TIFF", "BMP", "WEBP"],
            "supported_classes": list(SUPPORTED_GENERATOR_LABELS.values()) + ["Unknown / Inconclusive"],
            "unsupported_generators": UNSUPPORTED_GENERATORS,
            "preprocessing": "224x224 RGB bilinear, ViT norm ((x/255 - 0.5)/0.5)" if onnx_ready else "AutoImageProcessor / ViTImageProcessor fallback (224x224 RGB, ViT norm)",
            "hardware_requirements": "CPU (isolated FP32 ONNX subprocess, ~408 MB peak child RAM; weights 327.4 MB)" if onnx_ready else "CPU (>=4 GB cloud RAM recommended) or CUDA GPU; weights 327.3 MB",
            "memory_requirements": {"weights_mb": 327.4, "estimated_runtime_delta_mb": 408, "recommended_container_mb": 1024} if onnx_ready else {"weights_mb": 327.3, "estimated_runtime_delta_mb": 520, "recommended_container_mb": 4096},
            "model_status": "available_onnx_subprocess" if onnx_ready else ("missing_artifact" if ENABLE_ONNX_SUBPROCESS_V2 else ("available_lazy" if ENABLE_V2_LAZY_MODELS else "disabled_resource_limit")),
            "runtime_status": inf_status,
            "process_rss_mb": get_runtime_memory_mb(),
            "loaded": self.loaded,
            "inference_ready": bool((self.loaded and self.model is not None) or onnx_ready),
            "inference_status": inf_status,
            "error": self.load_error,
            "limitations": [
                "Trained on DALL-E, Stable Diffusion, and Real photographs ONLY — cannot directly attribute Midjourney, Google Imagen, FLUX, or newer proprietary models.",
                "Low-confidence predictions or out-of-set generators return UNKNOWN / INCONCLUSIVE.",
                "Fine-tuning scaffold for expanding to Midjourney/Imagen/FLUX is provided in scripts/train_generator_attribution_template.py (no extra weights bundled).",
                "Independent from binary AI-generated detection (CommFor-384) and manipulation detection (CASIA V2).",
            ],
        }

    def predict(
        self,
        pil_img: Image.Image,
        metadata: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        metadata = metadata or {}
        provenance = provenance or {}
        evidence: list[dict[str, str]] = []
        meta_hints: list[str] = []

        # 1. Inspect metadata hints (strictly supporting context, never sole proof)
        combined_text = " ".join(
            str(v)
            for v in (
                list((metadata.get("exif") or {}).values())
                + list((metadata.get("png_or_container_chunks") or {}).values())
                + list(metadata.get("editing_software_hints") or [])
            )
        ).lower()
        for kw, fam in METADATA_GENERATOR_MAP.items():
            if kw in combined_text and fam not in meta_hints:
                meta_hints.append(fam)
        if meta_hints:
            evidence.append({
                "source": "Container / EXIF Metadata",
                "finding": f"Software/text fields mention: {', '.join(meta_hints)}.",
                "note": "Metadata can be edited or stripped and is NOT cryptographic proof of origin.",
            })
        elif not metadata.get("has_exif"):
            evidence.append({
                "source": "Container / EXIF Metadata",
                "finding": "No EXIF metadata found.",
                "note": "Missing metadata is completely normal after messaging/social-media export and NEVER proves AI generation.",
            })

        ai_chunks = metadata.get("ai_metadata_chunk_keys") or []
        if ai_chunks:
            evidence.append({
                "source": "PNG Text Chunks",
                "finding": f"Embedded generation metadata keys detected: {', '.join(ai_chunks)}.",
                "note": "Commonly written by Stable Diffusion / ComfyUI / Automatic1111 workflows.",
            })

        # 2. C2PA provenance summary
        claim_gen = provenance.get("claim_generator")
        if provenance.get("status") in ("valid_signed", "manifest_untrusted", "invalid_signature"):
            evidence.append({
                "source": "C2PA Content Credentials",
                "finding": f"Status: {provenance.get('status')} | Claim generator: {claim_gen or 'unspecified'}.",
                "note": provenance.get("explanation", ""),
            })
        else:
            evidence.append({
                "source": "C2PA Content Credentials",
                "finding": f"Status: {provenance.get('status', 'absent')}.",
                "note": "No verified signing manifest available for attribution.",
            })

        synthid = verify_synthid_availability()
        evidence.append({
            "source": "Watermark Check (SynthID)",
            "finding": synthid["message"],
            "note": synthid["detail"],
        })

        # 3a. Optional isolated FP32 ONNX subprocess path (zero PyTorch in parent, zero INT8 drift!)
        if ENABLE_ONNX_SUBPROCESS_V2 and self.onnx_fp32_path.exists():
            t0 = time.perf_counter()
            rgb = ImageOps.exif_transpose(pil_img).convert("RGB").resize((224, 224), Image.BILINEAR)
            arr = ((np.asarray(rgb, dtype=np.float32) / 255.0) - 0.5) / 0.5
            x_np = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)
            try:
                sub = run_onnx_isolated(self.onnx_fp32_path, x_np, timeout_sec=90, max_mem_mb=700)
                logits = np.asarray(sub["outputs"][0], dtype=np.float64)
                logits = logits - np.max(logits)
                e = np.exp(logits)
                probs = (e / np.sum(e)).tolist()
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return self._build_attribution_response(
                    probs, meta_hints, provenance, synthid, evidence, elapsed_ms,
                    runtime_mode="onnx_fp32_isolated_subprocess",
                    subprocess_telemetry={
                        "child_rss_mb": sub.get("child_rss_mb"),
                        "child_peak_rss_mb": sub.get("child_peak_rss_mb"),
                        "worker_ms": sub.get("elapsed_ms"),
                        "torch_imported_child": sub.get("torch_imported"),
                    },
                )
            except Exception as exc:
                evidence.append({"source": "ONNX Subprocess", "finding": f"Isolated FP32 ONNX failed: {exc}", "note": "No score fabricated."})

        # 3b. Real pretrained PyTorch model inference (never fabricated)
        if not self.ensure_loaded():
            return {
                "status": "unavailable",
                "model_name": "NYUAD AI Generator Attribution (ViT-Base)",
                "model_version": self.version,
                "weight_source": f"https://huggingface.co/{self.repo_id}",
                "license": "Apache-2.0",
                "predicted_generator": "UNKNOWN / INCONCLUSIVE",
                "predicted_raw_class": None,
                "confidence": None,
                "ranked_predictions": [],
                "metadata_hints": meta_hints,
                "provenance_status": provenance.get("status", "absent"),
                "synthid": synthid,
                "supporting_evidence": evidence,
                "unsupported_generators": UNSUPPORTED_GENERATORS,
                "explanation": self.load_error or "Generator attribution model is unavailable.",
                "limitations": self.metadata_dict()["limitations"],
                "inference_ms": 0.0,
            }

        import torch

        t0 = time.perf_counter()
        rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits[0], dim=0).cpu().tolist()
        del inputs, outputs
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gc.collect()
        return self._build_attribution_response(
            probs, meta_hints, provenance, synthid, evidence, elapsed_ms,
            runtime_mode="pytorch_in_process",
        )

    def _build_attribution_response(
        self,
        probs: list[float],
        meta_hints: list[str],
        provenance: dict[str, Any],
        synthid: dict[str, Any],
        evidence: list[dict[str, str]],
        elapsed_ms: float,
        runtime_mode: str,
        subprocess_telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ranked = []
        for idx, p in enumerate(probs):
            raw_cls = self.id2label.get(idx, f"class_{idx}")
            ranked.append({
                "raw_class": raw_cls,
                "display_name": SUPPORTED_GENERATOR_LABELS.get(raw_cls, raw_cls.upper()),
                "probability": round(float(p), 4),
            })
        ranked.sort(key=lambda r: r["probability"], reverse=True)
        top = ranked[0]

        unsupported_hint = any(h in UNSUPPORTED_HINT_KEYWORDS for h in meta_hints)
        pred_class_upper = SUPPORTED_GENERATOR_LABELS.get(top["raw_class"], top["raw_class"].upper()).replace(" (Model Class)", "").upper()

        if top["probability"] < CONFIDENCE_THRESHOLD:
            pred_gen = "UNKNOWN / INCONCLUSIVE"
            domain_status = "AMBIGUOUS_LOW_SCORE"
            explanation = (
                f"Top model class '{top['display_name']}' reached an uncalibrated score of only {top['probability']*100:.1f}% "
                f"(below {CONFIDENCE_THRESHOLD*100:.0f}% threshold). Returning UNKNOWN / INCONCLUSIVE — authenticity is NOT established."
            )
        elif unsupported_hint:
            pred_gen = "UNKNOWN / INCONCLUSIVE"
            domain_status = "OUT_OF_DOMAIN_UNSUPPORTED_GENERATOR"
            explanation = (
                f"Metadata references unsupported generator(s) ({', '.join(meta_hints)}). "
                f"The 3-class checkpoint ONLY covers DALL-E, Stable Diffusion, and Real — unseen generators (such as Gemini, Veo, Imagen, Midjourney, FLUX) "
                f"can be misclassified as '{pred_class_upper}' ({top['probability']*100:.1f}% uncalibrated). Final assessment is UNKNOWN / INCONCLUSIVE."
            )
        elif top["raw_class"] == "real":
            pred_gen = "UNKNOWN / INCONCLUSIVE"
            domain_status = "CLOSED_3_CLASS_REAL_NOT_VERIFIED"
            explanation = (
                f"Model predicted class '{pred_class_upper}' with an uncalibrated model-class score of {top['probability']*100:.1f}%. "
                "This does NOT establish that the image is authentic. This closed 3-class checkpoint only knows OpenAI DALL-E, Stable Diffusion, and Real — "
                "unseen generators (Gemini, Midjourney, FLUX, Imagen, Firefly) are frequently assigned to the REAL / NON-SYNTHETIC class."
            )
        else:
            pred_gen = top["display_name"]
            domain_status = "CANDIDATE_MATCH_UNVERIFIED_3_CLASS"
            explanation = (
                f"3-class ViT checkpoint ranked '{top['display_name']}' highest with an uncalibrated model-class score of "
                f"{top['probability']*100:.1f}%. Treat this as an unverified candidate attribution only: unseen generators "
                "(Gemini, Midjourney, Imagen, FLUX) can still map into this class, and authenticity is NOT established."
            )

        forensic_structure = {
            "overall_assessment": pred_gen,
            "authenticity_status": "NOT ESTABLISHED",
            "model_prediction": f"{pred_class_upper} (3-class checkpoint: DALL-E / Stable Diffusion / Real)",
            "measured_score_label": "Uncalibrated model-class score (softmax logit share — NOT calibrated certainty)",
            "measured_score_value": top["probability"],
            "domain_status": domain_status,
            "evidence_observed": [
                f"Model raw class ranking: " + ", ".join(f"{r['display_name']} {r['probability']*100:.1f}%" for r in ranked) + ".",
                *(f"{e['source']}: {e['finding']}" for e in evidence),
            ],
            "scope_and_limitations": [
                "Closed 3-class checkpoint trained ONLY on OpenAI DALL-E, Stable Diffusion, and Real images.",
                "Temperature/Platt calibration has NOT been validated for this checkpoint; softmax values are uncalibrated model scores.",
                "Unseen generators (Google Gemini, Veo, Imagen, Midjourney, FLUX, Firefly, Sora) are outside its training scope.",
                "Separate forensic task from binary AI detection (CommFor-384) and image manipulation detection (CASIA V2).",
            ],
            "does_not_establish": [
                "A high REAL / NON-SYNTHETIC score does NOT establish that the image is authentic or photograph-origin.",
                "Does NOT rule out Gemini, Midjourney, FLUX, Imagen, or other generators outside the 3 training classes.",
                "Missing EXIF/C2PA metadata is normal after messaging/social-media export and does NOT prove AI generation or authenticity.",
            ],
        }

        return {
            "status": "completed",
            "runtime_mode": runtime_mode,
            "subprocess_telemetry": subprocess_telemetry,
            "model_name": "NYUAD AI Generator Attribution (ViT-Base)",
            "model_version": self.version,
            "weight_source": f"https://huggingface.co/{self.repo_id}",
            "license": "Apache-2.0",
            "predicted_generator": pred_gen,
            "predicted_class": pred_class_upper,
            "predicted_raw_class": top["raw_class"],
            "authenticity_status": "NOT ESTABLISHED",
            "domain_status": domain_status,
            "score_type": "uncalibrated_model_class_score",
            "confidence": top["probability"],
            "threshold_used": CONFIDENCE_THRESHOLD,
            "ranked_predictions": ranked,
            "metadata_hints": meta_hints,
            "provenance_status": provenance.get("status", "absent"),
            "synthid": synthid,
            "supporting_evidence": evidence,
            "unsupported_generators": UNSUPPORTED_GENERATORS,
            "explanation": explanation,
            "forensic_structure": forensic_structure,
            "limitations": self.metadata_dict()["limitations"],
            "inference_ms": elapsed_ms,
        }
