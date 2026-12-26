"""
TRUEPIXEL V2 (Tier 1) — Lightweight MIT AASIST ONNX Audio Anti-Spoofing Detector.

Uses ONNX Runtime directly (ZERO PyTorch imports!) so it runs safely inside
1 GB RAM containers with ~1.54 MB weights and minimal allocator overhead.

Source & License:
  - Repository: https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST
  - Original: https://github.com/clovaai/aasist (MIT, NAVER Corp.)
  - Weights: trained_models/aasist/aasist.onnx (1,615,195 bytes = 1.54 MB)

Verified Graph & Class Ordering (from upstream aasist.py & implementation-notes.md):
  - Input:  'wav' float32 [batch, 64600] @ 16,000 Hz mono (4.0375 s)
  - Pad:    Deterministic tile-repeat if len < 64600, else first 64600 samples
  - Output: 'logits' float32 [batch, 2]
            index 0 = spoof / synthetic
            index 1 = bona fide / genuine human speech

SCIENTIFIC HONESTY — LAB VS. REAL-WORLD PERFORMANCE:
  - ASVspoof2019_LA (in-domain lab):   0.83% EER  (n = 71,237)
  - ASVspoof2021_LA (telephony):      12.35% EER  (n = 181,566)
  - ASVspoof2021_DF (compressed):     17.04% EER  (n = 611,829)
  - ASVspoof5:                        35.53% EER
  - InTheWild (real-world voices):    43.01% EER  (n = 31,779)
  - DeepVoice:                        46.02% EER
  - CD-ADD:                           51.05% EER  (n = 20,786)
  AASIST is an ASVspoof2019-trained lab anti-spoofing baseline — NOT a universal
  detector of modern commercial/zero-shot AI voices or AI-generated music.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import AASIST_ONNX_PATH, ENABLE_AASIST_ONNX
from backend.runtime_metrics import get_runtime_memory_mb

try:
    import onnxruntime as ort
    HAS_ORT = True
    ORT_VERSION = getattr(ort, "__version__", "installed")
except Exception as _ort_exc:
    ort = None  # type: ignore
    HAS_ORT = False
    ORT_VERSION = None

TARGET_SR = 16000
AASIST_CUT = 64600  # Exact clovaai/aasist window (4.0375 s @ 16 kHz)
AASIST_HOP = 32300  # 50% overlap for longer recordings

PUBLISHED_BENCHMARKS = {
    "ASVspoof2019_LA_in_domain_eer_pct": 0.83,
    "ASVspoof2021_LA_eer_pct": 12.35,
    "ASVspoof2021_DF_eer_pct": 17.04,
    "ASVspoof5_eer_pct": 35.53,
    "InTheWild_real_world_eer_pct": 43.01,
    "DeepVoice_eer_pct": 46.02,
    "CD_ADD_eer_pct": 51.05,
}


def pad_fixed_aasist(x: np.ndarray, max_len: int = AASIST_CUT) -> np.ndarray:
    """Exact deterministic eval window matching clovaai/aasist data_utils.pad()."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    n = arr.shape[0]
    if n == 0:
        return np.zeros(max_len, dtype=np.float32)
    if n >= max_len:
        return arr[:max_len].astype(np.float32, copy=False)
    reps = (max_len // n) + 1
    return np.tile(arr, reps)[:max_len].astype(np.float32)


def _softmax_2(logits: np.ndarray) -> tuple[float, float]:
    z = np.asarray(logits, dtype=np.float64).reshape(2)
    z = z - np.max(z)
    e = np.exp(z)
    p = e / np.sum(e)
    return float(p[0]), float(p[1])  # (spoof_prob, bonafide_prob)


class AasistOnnxDetector:
    """Zero-PyTorch ONNX Runtime wrapper for MIT AASIST speech anti-spoofing."""

    def __init__(self, model_path: Path = AASIST_ONNX_PATH) -> None:
        self.model_path = Path(model_path)
        self.repo_id = "SpeechAntiSpoofingBenchmarks/AASIST"
        self.version = "aasist-onnx-asvspoof2019-mit-v1"
        self.session = None
        self.input_name = "wav"
        self.output_name = "logits"
        self.loaded = False
        self.load_error: str | None = None
        self.last_status = "unloaded_lazy"
        if not ENABLE_AASIST_ONNX:
            self.last_status = "disabled_resource_limit"
        elif not HAS_ORT:
            self.last_status = "not_installed"
            self.load_error = "onnxruntime is not installed."
        elif not self.model_path.exists():
            self.last_status = "not_installed"
            self.load_error = f"AASIST ONNX file missing at {self.model_path}"
        else:
            # Tiny 1.54 MB file — safe to load eagerly on CPU inside 1 GB containers
            self.ensure_loaded()

    def ensure_loaded(self) -> bool:
        if self.loaded and self.session is not None:
            return True
        if not ENABLE_AASIST_ONNX:
            self.load_error = "Disabled via TRUEPIXEL_ENABLE_AASIST_ONNX=0."
            self.last_status = "disabled_resource_limit"
            return False
        if not HAS_ORT:
            self.load_error = "onnxruntime is not installed."
            self.last_status = "not_installed"
            return False
        if not self.model_path.exists():
            self.load_error = f"AASIST ONNX file missing: {self.model_path}"
            self.last_status = "not_installed"
            return False
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            # CRITICAL for 1 GB containers: disables ORT's ~440 MB pre-allocated CPU arena!
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.input_name = sess.get_inputs()[0].name
            self.output_name = sess.get_outputs()[0].name
            self.session = sess
            self.loaded = True
            self.load_error = None
            self.last_status = "inference_ready"
            return True
        except Exception as exc:
            self.loaded = False
            self.session = None
            self.load_error = f"Failed to load AASIST ONNX: {exc}"
            self.last_status = "failed_to_load"
            return False

    def unload(self) -> bool:
        was_loaded = self.loaded or self.session is not None
        self.session = None
        self.loaded = False
        self.last_status = "unloaded_lazy" if ENABLE_AASIST_ONNX else "disabled_resource_limit"
        return was_loaded

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "id": "aasist_onnx_detector",
            "model_name": "AASIST Speech Anti-Spoofing (ONNX Runtime, No PyTorch)",
            "task": "audio_lab_anti_spoofing",
            "modality": "audio",
            "role": "primary_lightweight_onnx",
            "architecture": "AASIST (RawNet2 sinc-conv + heterogeneous graph attention, 0.298M params)",
            "version": self.version,
            "weight_source": f"https://huggingface.co/{self.repo_id} (aasist.onnx)",
            "license": "MIT (clovaai/aasist, NAVER Corp.)",
            "supported_formats": ["WAV", "MP3", "M4A", "FLAC", "OGG"],
            "preprocessing": "16 kHz mono float32 -> deterministic 64,600-sample window (tile-repeat if shorter) -> ONNX Runtime CPU",
            "hardware_requirements": f"CPU only via onnxruntime {ORT_VERSION or 'unavailable'} (no PyTorch); weights 1.54 MB",
            "memory_requirements": {"weights_mb": 1.54, "estimated_runtime_delta_mb": 22, "recommended_container_mb": 512},
            "model_status": "installed" if self.model_path.exists() else "not_installed",
            "runtime_status": self.last_status,
            "process_rss_mb": get_runtime_memory_mb(),
            "loaded": self.loaded,
            "inference_ready": bool(self.loaded and self.session is not None),
            "inference_status": self.last_status,
            "published_benchmarks": PUBLISHED_BENCHMARKS,
            "error": self.load_error,
            "limitations": [
                "LAB vs. REAL-WORLD GAP: 0.83% EER on in-domain ASVspoof2019_LA, but 43.01% EER on InTheWild, 46.02% on DeepVoice, and 35.53% on ASVspoof5.",
                "Trained on ASVspoof2019 LA studio speech attacks — does NOT reliably detect every modern zero-shot AI voice cloner, heavy background noise, or AI-generated music.",
                "Runs in ONNX Runtime without PyTorch; raw logits are uncalibrated for out-of-domain real-world uploads.",
                "Scores reflect speech anti-spoofing cues, NOT speech-to-text transcripts (Whisper is never used).",
            ],
        }

    def score_window(self, seg_16k: np.ndarray) -> dict[str, Any]:
        """Run single deterministic 64,600-sample ONNX Runtime forward pass."""
        if not self.ensure_loaded():
            raise RuntimeError(self.load_error or "AASIST ONNX detector unavailable.")
        wav = pad_fixed_aasist(seg_16k, AASIST_CUT).reshape(1, AASIST_CUT)
        logits = self.session.run([self.output_name], {self.input_name: wav})[0][0]
        spoof_p, bonafide_p = _softmax_2(logits)
        return {
            "logit_spoof": round(float(logits[0]), 4),
            "logit_bonafide": round(float(logits[1]), 4),
            "spoof_probability": round(spoof_p, 4),
            "bonafide_probability": round(bonafide_p, 4),
            "label": "spoof" if spoof_p >= 0.5 else "bonafide",
        }

    def analyze_waveform(self, y_16k: np.ndarray, max_segments: int = 12) -> dict[str, Any]:
        """Sliding-window ONNX analysis across a 16 kHz mono float32 waveform."""
        if not self.ensure_loaded():
            return {
                "status": "unavailable",
                "model_version": self.version,
                "runtime": f"onnxruntime {ORT_VERSION or 'unavailable'}",
                "error": self.load_error,
                "segments": [],
                "spoof_probability": None,
                "bonafide_probability": None,
                "published_benchmarks": PUBLISHED_BENCHMARKS,
            }

        t0 = time.perf_counter()
        n = len(y_16k)
        if n <= AASIST_CUT:
            starts = [0]
        else:
            starts = list(range(0, max(1, n - AASIST_CUT + 1), AASIST_HOP))
            if len(starts) > max_segments:
                step = len(starts) / float(max_segments)
                starts = [starts[int(i * step)] for i in range(max_segments)]

        segments: list[dict[str, Any]] = []
        spoof_scores: list[float] = []
        for s in starts:
            e = min(n, s + AASIST_CUT)
            seg = y_16k[s:e]
            seg_rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
            if seg_rms < 0.004:
                segments.append({
                    "start_sec": round(s / float(TARGET_SR), 2),
                    "end_sec": round(e / float(TARGET_SR), 2),
                    "synthetic_score": None,
                    "bonafide_score": None,
                    "label": "silent_skipped",
                    "suspicious": False,
                })
                continue
            out = self.score_window(seg)
            sp = out["spoof_probability"]
            spoof_scores.append(sp)
            segments.append({
                "start_sec": round(s / float(TARGET_SR), 2),
                "end_sec": round(e / float(TARGET_SR), 2),
                "synthetic_score": sp,
                "bonafide_score": out["bonafide_probability"],
                "logit_spoof": out["logit_spoof"],
                "logit_bonafide": out["logit_bonafide"],
                "label": "synthetic" if sp >= 0.5 else "human",
                "suspicious": bool(sp >= 0.65),
            })

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not spoof_scores:
            return {
                "status": "inconclusive_silent",
                "model_version": self.version,
                "runtime": f"onnxruntime {ORT_VERSION}",
                "inference_ms": elapsed_ms,
                "segments": segments,
                "spoof_probability": None,
                "bonafide_probability": None,
                "published_benchmarks": PUBLISHED_BENCHMARKS,
            }

        agg_spoof = round(float(0.55 * np.median(spoof_scores) + 0.45 * np.mean(spoof_scores)), 4)
        return {
            "status": "completed",
            "model_name": "AASIST Speech Anti-Spoofing (ONNX Runtime)",
            "model_version": self.version,
            "license": "MIT",
            "runtime": f"onnxruntime {ORT_VERSION} (CPU, no PyTorch)",
            "weight_size_mb": 1.54,
            "inference_ms": elapsed_ms,
            "spoof_probability": agg_spoof,
            "bonafide_probability": round(1.0 - agg_spoof, 4),
            "segments": segments,
            "suspicious_segments": [seg for seg in segments if seg["suspicious"]],
            "published_benchmarks": PUBLISHED_BENCHMARKS,
            "domain_caveat": (
                "Lab vs. Real-World Note: AASIST achieves 0.83% EER on in-domain ASVspoof2019_LA "
                "studio speech, but 43.01% EER on InTheWild real-world audio and 46.02% EER on DeepVoice. "
                "Treat this score as an investigative lab-spoofing signal, NOT proof of universal voice authenticity."
            ),
            "limitations": self.metadata_dict()["limitations"],
        }
