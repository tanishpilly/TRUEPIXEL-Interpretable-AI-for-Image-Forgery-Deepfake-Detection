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

import torch
from PIL import Image, ImageOps

from backend.config import ENABLE_V2_LAZY_MODELS, GEN_ATTRIBUTION_REPO, MAX_RSS_MB
from backend.forensic.provenance import verify_synthid_availability
from backend.runtime_metrics import get_runtime_memory_mb, memory_pressure_exceeded

SUPPORTED_GENERATOR_LABELS = {
    "dalle": "OpenAI DALL-E",
    "sd": "Stable Diffusion",
    "real": "Real / Non-Synthetic (Model Class)",
}

UNSUPPORTED_GENERATORS = [
    "Midjourney (not represented in NYUAD-ComNets checkpoint)",
    "Google Imagen (not represented in NYUAD-ComNets checkpoint)",
    "FLUX (not represented in NYUAD-ComNets checkpoint)",
    "Adobe Firefly / Ideogram / newer proprietary models",
]

METADATA_GENERATOR_MAP = {
    "dall-e": "OpenAI DALL-E",
    "dalle": "OpenAI DALL-E",
    "openai": "OpenAI DALL-E",
    "stable diffusion": "Stable Diffusion",
    "automatic1111": "Stable Diffusion",
    "comfyui": "Stable Diffusion / FLUX (workflow metadata)",
    "invokeai": "Stable Diffusion",
    "fooocus": "Stable Diffusion",
    "midjourney": "Midjourney",
    "imagen": "Google Imagen",
    "flux": "FLUX",
    "firefly": "Adobe Firefly",
}

CONFIDENCE_THRESHOLD = 0.62


class GeneratorAttributionDetector:
    """Lazy-loaded singleton wrapper for pretrained generator-origin attribution."""

    def __init__(self, repo_id: str = GEN_ATTRIBUTION_REPO) -> None:
        self.repo_id = repo_id
        self.version = f"nyuad-vit-base-attr-v1 ({repo_id})"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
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
        if not ENABLE_V2_LAZY_MODELS:
            self.load_error = (
                "Lazy V2 model loading is disabled via TRUEPIXEL_ENABLE_V2_MODELS=0 "
                "(1 GB container RAM protection). Upgrade backend to >=4 GB RAM to enable."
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
            from transformers import AutoImageProcessor, AutoModelForImageClassification, ViTImageProcessor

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
        inf_status = (
            "inference_ready"
            if self.loaded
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
            "role": "generator_attribution_lazy",
            "architecture": "ViTForImageClassification (vit-base-patch16-224-in21k)",
            "version": self.version,
            "weight_source": f"https://huggingface.co/{self.repo_id}",
            "license": "Apache-2.0",
            "supported_formats": ["JPEG", "PNG", "TIFF", "BMP", "WEBP"],
            "supported_classes": list(SUPPORTED_GENERATOR_LABELS.values()) + ["Unknown / Inconclusive"],
            "unsupported_generators": UNSUPPORTED_GENERATORS,
            "preprocessing": "AutoImageProcessor / ViTImageProcessor fallback (224x224 RGB, ViT norm)",
            "hardware_requirements": "CPU (>=4 GB cloud RAM recommended) or CUDA GPU; weights 327.3 MB",
            "memory_requirements": {"weights_mb": 327.3, "estimated_runtime_delta_mb": 520, "recommended_container_mb": 4096},
            "model_status": "available_lazy" if ENABLE_V2_LAZY_MODELS else "disabled_resource_limit",
            "runtime_status": inf_status,
            "process_rss_mb": get_runtime_memory_mb(),
            "loaded": self.loaded,
            "inference_ready": bool(self.loaded and self.model is not None),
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

        # 3. Real pretrained model inference (never fabricated)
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

        t0 = time.perf_counter()
        rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits[0], dim=0).cpu().tolist()
        del inputs, outputs
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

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

        # Check for conflicting unsupported metadata hint (e.g., FLUX/Imagen/Midjourney)
        unsupported_hint = any(
            h in ("Midjourney", "Google Imagen", "FLUX", "Adobe Firefly")
            for h in meta_hints
        )

        if top["probability"] < CONFIDENCE_THRESHOLD:
            pred_gen = "UNKNOWN / INCONCLUSIVE"
            explanation = (
                f"Top model class '{top['display_name']}' reached only {top['probability']*100:.1f}% "
                f"(below {CONFIDENCE_THRESHOLD*100:.0f}% attribution threshold). Returning UNKNOWN / INCONCLUSIVE "
                "rather than forcing an unreliable generator attribution."
            )
        elif unsupported_hint and top["raw_class"] != "real":
            pred_gen = "UNKNOWN / INCONCLUSIVE"
            explanation = (
                f"Model leaned toward '{top['display_name']}' ({top['probability']*100:.1f}%), "
                f"but metadata references unsupported generator(s) ({', '.join(meta_hints)}). "
                "Because the pretrained attribution model only knows DALL-E, Stable Diffusion, and Real, "
                "the final attribution is marked UNKNOWN / INCONCLUSIVE."
            )
        else:
            pred_gen = top["display_name"]
            explanation = (
                f"Pretrained ViT attribution model ranked '{top['display_name']}' highest at "
                f"{top['probability']*100:.1f}%. Note: this model ONLY distinguishes OpenAI DALL-E, "
                "Stable Diffusion, and Real images — unseen generators (Midjourney, Imagen, FLUX) "
                "can be misclassified into one of these three classes."
            )

        gc.collect()
        return {
            "status": "completed",
            "model_name": "NYUAD AI Generator Attribution (ViT-Base)",
            "model_version": self.version,
            "weight_source": f"https://huggingface.co/{self.repo_id}",
            "license": "Apache-2.0",
            "predicted_generator": pred_gen,
            "predicted_raw_class": top["raw_class"],
            "confidence": top["probability"],
            "threshold_used": CONFIDENCE_THRESHOLD,
            "ranked_predictions": ranked,
            "metadata_hints": meta_hints,
            "provenance_status": provenance.get("status", "absent"),
            "synthid": synthid,
            "supporting_evidence": evidence,
            "unsupported_generators": UNSUPPORTED_GENERATORS,
            "explanation": explanation,
            "limitations": self.metadata_dict()["limitations"],
            "inference_ms": elapsed_ms,
        }
