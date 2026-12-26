"""
TRUEPIXEL V2 — Central Pretrained Model Registry.

Single authoritative catalog describing every integrated, lazy-loaded, optional,
planned, and unavailable forensic component — with truthful load status,
licensing, input specs, hardware requirements, and limitations.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from backend.config import CONTAINER_MEMORY_LIMIT_MB, ENABLE_V2_LAZY_MODELS
from backend.forensic.provenance import C2PA_IMPORT_ERROR, C2PA_VERSION, HAS_C2PA
from backend.runtime_metrics import runtime_telemetry_dict


def build_model_registry(
    commfor_detector: Any,
    forgery_detector: Any,
    ai_gen_detector: Any,
    gen_attr_detector: Any,
    video_detector: Any,
    audio_detector: Any,
) -> dict[str, Any]:
    has_yolo = importlib.util.find_spec("ultralytics") is not None

    entries: list[dict[str, Any]] = [
        {
            "id": "commfor_ai_detector",
            "model_name": "OwensLab CommFor-384 (CVPR 2025)",
            "task": "highres_ai_image_detection",
            "modality": "image",
            "role": "primary_eager",
            "architecture": "ViT-S/16 @ 384x384",
            "version": commfor_detector.version,
            "weight_source": "https://huggingface.co/OwensLab/commfor-model-384",
            "license": "MIT",
            "supported_formats": ["JPEG", "PNG", "TIFF", "BMP", "WEBP"],
            "preprocessing": "Resize(440 BILINEAR) -> CenterCrop(384) -> ImageNet norm -> Val-Platt",
            "hardware_requirements": "CPU (~350 MB RSS) or CUDA GPU; weights ~88 MB",
            "loaded": bool(commfor_detector.loaded),
            "inference_status": "ready" if commfor_detector.loaded else "error",
            "error": commfor_detector.load_error,
            "limitations": [
                "Not universal across all unseen generators (misses on Imagen3, CommunityAI, heavy social-media JPEG).",
                "Separate task from manipulation detection (CASIA V2) and generator attribution.",
            ],
        },
        {
            "id": "forgery_detector",
            "model_name": "CASIA 2.0 Forgery Detector (V2 Grouped)",
            "task": "image_manipulation_detection",
            "modality": "image",
            "role": "primary_eager",
            "architecture": f"{forgery_detector.arch} + Grad-CAM",
            "version": forgery_detector.version,
            "weight_source": "Local trained checkpoint (trained_models/casia_forgery_grouped_v2.pt)",
            "license": "Project research weights (CASIA 2.0 dataset: academic use)",
            "supported_formats": ["JPEG", "PNG", "TIFF", "BMP", "WEBP"],
            "preprocessing": "Resize(224x224) -> ImageNet norm -> Val temperature scaling (T=1.4713)",
            "hardware_requirements": "CPU (~16 MB weights) or CUDA GPU",
            "loaded": bool(forgery_detector.loaded),
            "inference_status": "ready" if forgery_detector.loaded else "error",
            "error": forgery_detector.load_error,
            "limitations": [
                "Held-out leak-free grouped test: Acc 71.50%, F1 68.49%, AUC 0.7859, Splicing rec 73.00%, Copy-move rec 80.38%.",
                "Grad-CAM visualizes attention, NOT pixel-level ground-truth segmentation.",
            ],
        },
        {
            "id": "ai_generated_detector",
            "model_name": "CIFAKE Reference CNN (32x32)",
            "task": "lowres_ai_image_detection",
            "modality": "image",
            "role": "secondary_eager",
            "architecture": "CifakeResNet32 (native 32x32)",
            "version": ai_gen_detector.version,
            "weight_source": "Local trained checkpoint (trained_models/cifake_aigen_best.pt)",
            "license": "Project research weights (CIFAKE dataset: research/educational)",
            "supported_formats": ["JPEG", "PNG", "BMP", "WEBP"],
            "preprocessing": "Native 32x32 RGB (strictly out-of-domain above 64x64)",
            "hardware_requirements": "CPU (~2 MB weights)",
            "loaded": bool(ai_gen_detector.loaded),
            "inference_status": "ready" if ai_gen_detector.loaded else "error",
            "error": ai_gen_detector.load_error,
            "limitations": [
                "Valid ONLY for 32x32 CIFAR-style images (excluded from hi-res verdicts).",
            ],
        },
        gen_attr_detector.metadata_dict(),
        video_detector.metadata_dict(),
        video_detector.videomae_metadata_dict(),
        audio_detector.metadata_dict(),
        {
            "id": "aasist_audio_candidate",
            "model_name": "AASIST Graph-Attention Anti-Spoofing (Evaluated Candidate)",
            "task": "audio_spoofing_detection_benchmark",
            "modality": "audio",
            "role": "evaluated_not_integrated",
            "architecture": "AASIST (RawNet2 sinc-conv + heterogeneous graph attention)",
            "version": "ASVspoof2019-LA (1.28 MB checkpoint)",
            "weight_source": "https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST",
            "license": "MIT",
            "supported_formats": ["WAV (16 kHz mono)"],
            "preprocessing": "Fixed 64,600-sample waveform crop/pad",
            "hardware_requirements": "CPU (~120 MB RSS); weights 1.28 MB",
            "loaded": False,
            "inference_status": "planned",
            "error": "Evaluated candidate only — requires exact upstream AASIST graph-attention module class matching the checkpoint state_dict. Wav2Vec2-V2 remains the active verified audio detector.",
            "limitations": [
                "Not yet benchmarked in TRUEPIXEL; listed for future multi-model audio cross-validation.",
            ],
        },
        {
            "id": "opencv_yunet_face",
            "model_name": "OpenCV YuNet ONNX Face Detector",
            "task": "video_face_region_extraction",
            "modality": "video",
            "role": "helper_active",
            "architecture": "YuNet CNN (cv2.FaceDetectorYN ONNX)",
            "version": "face_detection_yunet_2023mar" if video_detector.yunet is not None else video_detector.face_detector_kind,
            "weight_source": "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
            "license": "MIT",
            "supported_formats": ["Video frames (BGR/RGB)"],
            "preprocessing": "Dynamic input resize -> YuNet score_thresh=0.70, nms=0.30",
            "hardware_requirements": "CPU (~13 MB RSS delta); weights 227 KB",
            "loaded": video_detector.yunet is not None or video_detector.face_cascade is not None,
            "inference_status": "inference_ready" if (video_detector.yunet is not None or video_detector.face_cascade is not None) else "unavailable",
            "error": None if video_detector.yunet is not None else "YuNet ONNX missing; OpenCV 5.1+ removed legacy CascadeClassifier/Haar XML.",
            "limitations": [
                "Face region localization helper ONLY — NOT a deepfake detector.",
                "Non-face frames fall back cleanly to full-frame scoring.",
            ],
        },
        {
            "id": "yolo_face_object_tracker",
            "model_name": "YOLO Face/Object Extractor (Optional)",
            "task": "video_object_and_face_localization",
            "modality": "video",
            "role": "optional_not_for_ai_detection",
            "architecture": "YOLOv8/YOLO11 (ultralytics)",
            "version": "optional_not_installed" if not has_yolo else "installed",
            "weight_source": "https://github.com/ultralytics/ultralytics",
            "license": "AGPL-3.0 (Ultralytics — review before commercial use)",
            "supported_formats": ["Images", "Video frames"],
            "preprocessing": "Letterbox resize -> RGB tensor",
            "hardware_requirements": "CPU/GPU (optional extra dependency)",
            "loaded": False,
            "inference_status": "available_optional" if has_yolo else "not_installed",
            "error": None if has_yolo else "Install `ultralytics` only if multi-object tracking across video frames is required. YOLO is NEVER used as an AI-generated image detector.",
            "limitations": [
                "Object/face localization helper ONLY — NOT an AI-generated image or deepfake detector.",
            ],
        },
        {
            "id": "c2pa_verifier",
            "model_name": "C2PA Content Credentials Verifier",
            "task": "cryptographic_provenance_verification",
            "modality": "provenance",
            "role": "active_verifier",
            "architecture": "c2pa-python (Rust c2pa-rs binding)",
            "version": C2PA_VERSION or "unavailable",
            "weight_source": "https://pypi.org/project/c2pa-python/",
            "license": "Apache-2.0 / MIT",
            "supported_formats": ["JPEG", "PNG", "WEBP", "TIFF", "MP4", "MOV", "WAV"],
            "preprocessing": "Container JUMBF manifest & COSE signature inspection",
            "hardware_requirements": "CPU (minimal RAM)",
            "loaded": HAS_C2PA,
            "inference_status": "ready" if HAS_C2PA else "not_installed",
            "error": None if HAS_C2PA else "Install `c2pa-python` for cryptographic verification.",
            "limitations": [
                "Missing credentials do NOT prove manipulation or AI origin.",
                "Self-signed or non-trust-list certificates report `manifest_untrusted`.",
            ],
        },
        {
            "id": "synthid_verifier",
            "model_name": "Google DeepMind SynthID Watermark Check",
            "task": "watermark_verification",
            "modality": "provenance",
            "role": "unavailable_external",
            "architecture": "Proprietary (Google DeepMind)",
            "version": "unavailable",
            "weight_source": "Not publicly distributed for offline verification",
            "license": "Proprietary",
            "supported_formats": [],
            "preprocessing": "N/A",
            "hardware_requirements": "N/A",
            "loaded": False,
            "inference_status": "unavailable",
            "error": "Verification unavailable for this content or provider.",
            "limitations": [
                "No official open offline SynthID verification detector exists for third-party uploads. TRUEPIXEL never fabricates watermark checks.",
            ],
        },
        {
            "id": "supervised_segmentation_slot",
            "model_name": "Supervised Manipulation Segmentation (TruFor / MVSS-Net)",
            "task": "pixel_level_manipulation_localization",
            "modality": "image",
            "role": "planned_not_integrated",
            "architecture": "Dual-stream / Noiseprint++ / Multi-View Segmentation",
            "version": "not_integrated",
            "weight_source": "External academic repositories (license verification pending)",
            "license": "Research-only / Non-commercial (pending review)",
            "supported_formats": ["JPEG", "PNG", "TIFF"],
            "preprocessing": "TBD",
            "hardware_requirements": "GPU recommended (>= 4 GB VRAM)",
            "loaded": False,
            "inference_status": "planned",
            "error": "Not loaded. Audited Hugging Face candidates: `benjaik/trufor-ph2` uses academic/non-commercial GRIP-UNINA terms and raw .pth.tar requiring full TruFor codebase; `yeliudev/CATNet` on HF is remote-sensing iSAID Mask-RCNN (NOT image forgery localization). TRUEPIXEL keeps Grad-CAM + PixelDNA heuristic regions clearly separated from supervised segmentation.",
            "limitations": [
                "Do not claim pixel-level ground-truth segmentation until a supervised localization network is benchmarked against CASIA 2.0 masks.",
            ],
        },
    ]

    # Ensure every entry exposes standardized V2 status, memory, and input fields
    default_mem = {
        "commfor_ai_detector": {"weights_mb": 88.0, "estimated_runtime_delta_mb": 350, "recommended_container_mb": 1024},
        "forgery_detector": {"weights_mb": 16.0, "estimated_runtime_delta_mb": 140, "recommended_container_mb": 1024},
        "ai_generated_detector": {"weights_mb": 2.0, "estimated_runtime_delta_mb": 40, "recommended_container_mb": 512},
        "opencv_yunet_face": {"weights_mb": 0.23, "estimated_runtime_delta_mb": 13, "recommended_container_mb": 512},
        "aasist_audio_candidate": {"weights_mb": 1.28, "estimated_runtime_delta_mb": 120, "recommended_container_mb": 1024},
        "yolo_face_object_tracker": {"weights_mb": None, "estimated_runtime_delta_mb": 300, "recommended_container_mb": 2048},
        "c2pa_verifier": {"weights_mb": 0.0, "estimated_runtime_delta_mb": 15, "recommended_container_mb": 512},
        "synthid_verifier": {"weights_mb": None, "estimated_runtime_delta_mb": None, "recommended_container_mb": None},
        "supervised_segmentation_slot": {"weights_mb": None, "estimated_runtime_delta_mb": 1200, "recommended_container_mb": 4096},
    }
    for e in entries:
        inf = e.get("inference_status", "unknown")
        if inf == "ready":
            e["inference_status"] = "inference_ready"
            inf = "inference_ready"
        e.setdefault("memory_requirements", default_mem.get(e["id"], {"weights_mb": None, "estimated_runtime_delta_mb": None, "recommended_container_mb": None}))
        e.setdefault("inference_ready", bool(e.get("loaded") and inf == "inference_ready"))
        e.setdefault(
            "model_status",
            "installed"
            if e.get("loaded")
            else ("planned" if inf == "planned" else ("not_installed" if inf == "not_installed" else ("unavailable" if inf == "unavailable" else "available"))),
        )
        e.setdefault("runtime_status", inf)
        if e["id"] == "c2pa_verifier" and not HAS_C2PA and C2PA_IMPORT_ERROR:
            e["error"] = f"c2pa-python runtime unavailable: {C2PA_IMPORT_ERROR}"

    telemetry = runtime_telemetry_dict(CONTAINER_MEMORY_LIMIT_MB)
    telemetry["v2_lazy_models_enabled"] = bool(ENABLE_V2_LAZY_MODELS)

    summary = {
        "total_registered": len(entries),
        "loaded_now": sum(1 for e in entries if e["loaded"]),
        "inference_ready": sum(1 for e in entries if e.get("inference_ready")),
        "lazy_available": sum(1 for e in entries if e["runtime_status"] == "unloaded_lazy"),
        "disabled_resource_limit": sum(1 for e in entries if e["runtime_status"] == "disabled_resource_limit"),
        "failed_to_load": sum(1 for e in entries if e["runtime_status"] == "failed_to_load"),
        "unavailable_or_planned": sum(1 for e in entries if e["runtime_status"] in ("unavailable", "planned", "not_installed")),
    }
    return {"summary": summary, "runtime_telemetry": telemetry, "models": entries}
