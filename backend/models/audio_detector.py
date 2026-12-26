"""
TRUEPIXEL V2 — Audio Synthetic Speech & Voice-Cloning Forensics Service.

Architecture:
  - Audio decoding: `soundfile` (WAV/FLAC/OGG), stdlib `wave` fallback, and
    `imageio-ffmpeg` CLI conversion fallback (MP3/M4A/etc.) to 16 kHz mono float32.
  - Pretrained anti-spoofing classifier: Apache-2.0 Wav2Vec2-based model
    `MelodyMachine/Deepfake-audio-detection-V2` (lazy-loaded singleton).
    NOT Whisper / NOT ASR — speech recognition is NEVER used as authenticity proof.
  - Acoustic forensics: RMS energy, silence ratio, zero-crossing rate,
    spectral centroid, spectral flatness, clipping ratio.
  - Visualizations: real waveform PNG and real log-mel/STFT spectrogram PNG.
  - Segment-level sliding-window inference (4-second windows, 2-second hop).
"""

from __future__ import annotations

import gc
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from backend.config import (
    ALLOWED_AUDIO_EXTENSIONS,
    AUDIO_DEEPFAKE_REPO,
    ENABLE_V2_LAZY_MODELS,
    MAX_RSS_MB,
    RUNTIME_DIR,
)
from backend.models.aasist_onnx_detector import AasistOnnxDetector
from backend.runtime_metrics import get_runtime_memory_mb, memory_pressure_exceeded

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except Exception:
    sf = None  # type: ignore
    HAS_SOUNDFILE = False

try:
    import imageio_ffmpeg
    HAS_IMAGEIO_FFMPEG = True
except Exception:
    imageio_ffmpeg = None  # type: ignore
    HAS_IMAGEIO_FFMPEG = False

TARGET_SR = 16000
MAX_AUDIO_DURATION_SEC = 60.0  # Bound decode + spectrogram RAM safely inside 1 GB containers


def _to_rel(path: Path) -> str | None:
    try:
        return path.resolve().relative_to(RUNTIME_DIR.resolve()).as_posix()
    except ValueError:
        return None


def _get_ffmpeg_exe() -> str | None:
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    if HAS_IMAGEIO_FFMPEG:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None
    return None


def _probe_audio_info(audio_path: Path) -> tuple[int | None, int | None, float | None]:
    """Read header metadata WITHOUT decoding the entire file into RAM."""
    if HAS_SOUNDFILE:
        try:
            info = sf.info(str(audio_path))
            return int(info.samplerate), int(info.channels), float(info.duration)
        except Exception:
            pass
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                nf = wf.getnframes()
                return int(sr), int(ch), (nf / float(max(1, sr)))
        except Exception:
            pass
    return None, None, None


def _load_audio_mono_16k(audio_path: Path, max_duration_sec: float = MAX_AUDIO_DURATION_SEC) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode bounded (<=60s) 16 kHz mono float32 in [-1, 1] without OOMing 1 GB containers."""
    samples: np.ndarray | None = None
    orig_sr, orig_channels, probed_dur = _probe_audio_info(audio_path)
    orig_sr = int(orig_sr or 0)
    orig_channels = int(orig_channels or 1)
    decoder_used = "unknown"
    ext = audio_path.suffix.lower()
    truncated = False

    # 1. Prefer streaming FFmpeg for compressed/lossy formats (MP3/M4A/OGG/AAC) —
    #    handles corrupt trailing ID3/MPEG headers safely and caps output at <=60s mono 16 kHz
    #    (~1.92 MB float32 max instead of decoding a multi-minute stereo MP3 into RAM!).
    def _decode_with_ffmpeg() -> tuple[np.ndarray, int, int, float | None]:
        ff_exe = _get_ffmpeg_exe()
        if not ff_exe:
            raise ValueError(
                f"Cannot decode '{ext}' without ffmpeg codec support. "
                "Upload WAV/FLAC or ensure imageio-ffmpeg/ffmpeg is installed."
            )
        tmp_wav = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = Path(tf.name)
            proc = subprocess.run(
                [
                    ff_exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-protocol_whitelist", "file,pipe",
                    "-err_detect", "ignore_err",
                    "-i", str(audio_path),
                    "-t", str(int(max_duration_sec)),
                    "-vn", "-ac", "1", "-ar", str(TARGET_SR),
                    "-f", "wav", str(tmp_wav),
                ],
                capture_output=True,
                timeout=45,
            )
            if proc.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size <= 44:
                err_txt = proc.stderr.decode("utf-8", errors="replace").replace(str(audio_path), audio_path.name).replace(str(tmp_wav), "output.wav").strip()[:180]
                raise ValueError(f"FFmpeg failed to decode audio stream: {err_txt or 'invalid or unsupported format'}")
            with wave.open(str(tmp_wav), "rb") as wf:
                sr_out = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            arr_out = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return arr_out, sr_out, 1, None
        finally:
            if tmp_wav is not None:
                try:
                    tmp_wav.unlink(missing_ok=True)
                except Exception:
                    pass

    if ext in {".mp3", ".m4a", ".aac", ".ogg", ".wma", ".opus"}:
        try:
            samples, decoded_sr, _ch, _ = _decode_with_ffmpeg()
            if orig_sr <= 0:
                orig_sr = decoded_sr
            if probed_dur is not None and probed_dur > max_duration_sec + 0.05:
                truncated = True
            elif len(samples) >= int(max_duration_sec * TARGET_SR) - 10:
                truncated = True
            decoder_used = "ffmpeg_bounded"
            decoded_is_16k = (decoded_sr == TARGET_SR)
        except Exception:
            samples = None
            decoded_is_16k = False
    else:
        decoded_is_16k = False

    # 2. Bounded soundfile read (WAV, FLAC, OGG) — never reads beyond max_duration_sec!
    if samples is None and HAS_SOUNDFILE:
        try:
            info = sf.info(str(audio_path))
            orig_sr = int(info.samplerate)
            orig_channels = int(info.channels)
            probed_dur = float(info.duration)
            max_frames = max(1, int(round(orig_sr * max_duration_sec)))
            if info.frames > max_frames:
                truncated = True
            data, sr = sf.read(str(audio_path), frames=max_frames, dtype="float32", always_2d=True)
            orig_sr = int(sr)
            orig_channels = int(data.shape[1])
            samples = data.mean(axis=1)
            del data
            decoder_used = "soundfile_bounded"
            decoded_is_16k = (orig_sr == TARGET_SR)
        except Exception:
            samples = None

    # 3. Bounded stdlib wave fallback (uncompressed PCM WAV)
    if samples is None and ext == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                orig_channels = wf.getnchannels()
                orig_sr = wf.getframerate()
                sampwidth = wf.getsampwidth()
                nframes = wf.getnframes()
                probed_dur = nframes / float(max(1, orig_sr))
                max_frames = max(1, int(round(orig_sr * max_duration_sec)))
                if nframes > max_frames:
                    truncated = True
                raw = wf.readframes(min(nframes, max_frames))
            if sampwidth == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif sampwidth == 4:
                arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes.")
            if orig_channels > 1:
                arr = arr.reshape(-1, orig_channels).mean(axis=1)
            samples = arr
            decoder_used = "stdlib_wave_bounded"
            decoded_is_16k = (orig_sr == TARGET_SR)
        except Exception:
            samples = None

    # 4. Final FFmpeg fallback for any other format / malformed header
    if samples is None:
        samples, decoded_sr, _ch, _ = _decode_with_ffmpeg()
        if orig_sr <= 0:
            orig_sr = decoded_sr
        if len(samples) >= int(max_duration_sec * TARGET_SR) - 10:
            truncated = True
        decoder_used = "ffmpeg_bounded"
        decoded_is_16k = (decoded_sr == TARGET_SR)

    if samples is None or len(samples) == 0:
        raise ValueError("Audio file contains no decodable samples.")

    # Resample to 16 kHz only if not already decoded at 16 kHz by ffmpeg
    if not decoded_is_16k and orig_sr != TARGET_SR and orig_sr > 0:
        gcd = int(np.gcd(orig_sr, TARGET_SR))
        up = TARGET_SR // gcd
        down = orig_sr // gcd
        if up > 200 or down > 200:
            new_len = max(1, int(round(len(samples) * TARGET_SR / orig_sr)))
            samples_16k = signal.resample(samples, new_len).astype(np.float32)
        else:
            samples_16k = signal.resample_poly(samples, up, down).astype(np.float32)
    else:
        samples_16k = samples.astype(np.float32, copy=False)

    # Hard cap in case header mismatch slipped through
    hard_max = int(max_duration_sec * TARGET_SR)
    if len(samples_16k) > hard_max:
        samples_16k = samples_16k[:hard_max]
        truncated = True

    samples_16k = np.clip(samples_16k, -1.0, 1.0)
    analyzed_duration = len(samples_16k) / float(TARGET_SR)
    total_duration = probed_dur if (probed_dur is not None and probed_dur >= analyzed_duration) else analyzed_duration
    meta = {
        "original_sample_rate": orig_sr or TARGET_SR,
        "target_sample_rate": TARGET_SR,
        "original_channels": orig_channels,
        "duration_seconds": round(analyzed_duration, 3),
        "original_duration_seconds": round(total_duration, 3),
        "truncated_to_max_seconds": bool(truncated),
        "max_duration_cap_seconds": int(max_duration_sec),
        "sample_count_16k": int(len(samples_16k)),
        "decoder": decoder_used,
    }
    return samples_16k, meta


def _compute_acoustic_features(y: np.ndarray, sr: int = TARGET_SR) -> dict[str, Any]:
    rms = float(np.sqrt(np.mean(y ** 2)))
    peak = float(np.max(np.abs(y)))
    silence_ratio = float(np.mean(np.abs(y) < 0.01))
    clipping_ratio = float(np.mean(np.abs(y) >= 0.99))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(y)))))

    freqs, _times, Sxx = signal.spectrogram(y, fs=sr, nperseg=min(512, max(64, len(y))), noverlap=min(256, max(32, len(y) // 2)))
    mag = np.sqrt(np.maximum(Sxx, 1e-12))
    mag_sum = np.sum(mag, axis=0) + 1e-12
    centroid = float(np.mean(np.sum(freqs[:, None] * mag, axis=0) / mag_sum))
    geo_mean = np.exp(np.mean(np.log(mag + 1e-12), axis=0))
    arith_mean = np.mean(mag, axis=0) + 1e-12
    flatness = float(np.mean(geo_mean / arith_mean))

    return {
        "rms_energy": round(rms, 5),
        "peak_amplitude": round(peak, 4),
        "silence_ratio": round(silence_ratio, 4),
        "clipping_ratio": round(clipping_ratio, 5),
        "zero_crossing_rate": round(zcr, 4),
        "spectral_centroid_hz": round(centroid, 1),
        "spectral_flatness": round(flatness, 4),
        "is_mostly_silent": bool(rms < 0.005 or silence_ratio >= 0.95),
    }


def _render_waveform_and_spectrogram(y: np.ndarray, out_dir: Path, sr: int = TARGET_SR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wave_path = out_dir / "waveform.png"
    spec_path = out_dir / "spectrogram.png"

    # Downsample for plotting efficiency
    step = max(1, len(y) // 4000)
    yp = y[::step]
    t = np.linspace(0.0, len(y) / float(sr), len(yp))

    fig, ax = plt.subplots(figsize=(8.0, 2.2), dpi=130)
    fig.patch.set_facecolor("#11100E")
    ax.set_facecolor("#11100E")
    ax.plot(t, yp, color="#C96A3A", linewidth=0.75)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Time (s)", color="#9E978C", fontsize=8)
    ax.set_ylabel("Amplitude", color="#9E978C", fontsize=8)
    ax.tick_params(colors="#70695F", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#2A2723")
    ax.grid(color="#2A2723", linestyle=":", linewidth=0.5, axis="y")
    plt.tight_layout(pad=0.6)
    fig.savefig(wave_path, facecolor="#11100E")
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8.0, 2.6), dpi=130)
    fig2.patch.set_facecolor("#11100E")
    ax2.set_facecolor("#11100E")
    nper = min(512, max(64, len(y)))
    freqs, times, Sxx = signal.spectrogram(y, fs=sr, nperseg=nper, noverlap=nper // 2)
    sdb = 10.0 * np.log10(np.maximum(Sxx, 1e-10))
    # Use imshow (constant memory) instead of vertex-heavy gouraud pcolormesh (OOMs on long clips!)
    t_end = float(times[-1]) if len(times) else (len(y) / float(sr))
    f_end = float(freqs[-1] / 1000.0) if len(freqs) else (sr / 2000.0)
    ax2.imshow(sdb, aspect="auto", origin="lower", extent=[0.0, t_end, 0.0, f_end], cmap="inferno", interpolation="bilinear")
    ax2.set_xlabel("Time (s)", color="#9E978C", fontsize=8)
    ax2.set_ylabel("Freq (kHz)", color="#9E978C", fontsize=8)
    ax2.tick_params(colors="#70695F", labelsize=7)
    for spine in ax2.spines.values():
        spine.set_color("#2A2723")
    plt.tight_layout(pad=0.6)
    fig2.savefig(spec_path, facecolor="#11100E")
    plt.close(fig2)
    del Sxx, sdb

    return wave_path, spec_path


class AudioForensicsService:
    """Lazy-loaded Wav2Vec2 synthetic speech / voice-cloning detector."""

    def __init__(self, repo_id: str = AUDIO_DEEPFAKE_REPO) -> None:
        self.repo_id = repo_id
        self.version = f"wav2vec2-deepfake-v2 ({repo_id})"
        self.device: Any = "cpu"
        self.extractor = None
        self.model = None
        self.fake_idx = 0
        self.loaded = False
        self.load_error: str | None = None
        self.last_status = "unloaded_lazy"
        # Tier 1 zero-PyTorch MIT ONNX anti-spoofing baseline (1.54 MB, safe inside 1 GB RAM)
        self.aasist = AasistOnnxDetector()

    def aasist_metadata_dict(self) -> dict[str, Any]:
        return self.aasist.metadata_dict()

    def unload(self) -> bool:
        """Release cached weights from RAM to reclaim memory on constrained hosts."""
        was_loaded = self.loaded or self.model is not None
        self.model = None
        self.extractor = None
        self.loaded = False
        self.last_status = "disabled" if not ENABLE_V2_LAZY_MODELS else "unloaded_lazy"
        gc.collect()
        return was_loaded

    def ensure_loaded(self) -> bool:
        if self.loaded and self.model is not None and self.extractor is not None:
            return True
        if not ENABLE_V2_LAZY_MODELS:
            self.load_error = (
                "Wav2Vec2 audio model is currently unavailable in this runtime "
                "(memory-gated via TRUEPIXEL_ENABLE_V2_MODELS=0). AASIST ONNX remains available "
                "where installed; quantized ONNX or a higher-memory runtime can enable Wav2Vec2."
            )
            self.last_status = "disabled_resource_limit"
            return False
        over, rss = memory_pressure_exceeded(MAX_RSS_MB, head_room_mb=500)
        if over:
            self.load_error = (
                f"Skipped loading '{self.repo_id}' to avoid OOM: current RSS {rss} MiB "
                f"exceeds safe headroom under TRUEPIXEL_MAX_RSS_MB={MAX_RSS_MB}."
            )
            self.last_status = "disabled_resource_limit"
            return False
        try:
            import torch
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.last_status = "loading"
            self.extractor = AutoFeatureExtractor.from_pretrained(self.repo_id)
            model = AutoModelForAudioClassification.from_pretrained(self.repo_id)
            model.to(self.device)
            model.eval()
            self.model = model
            id2label = {int(k): str(v).lower() for k, v in (model.config.id2label or {}).items()}
            self.fake_idx = next((k for k, v in id2label.items() if "fake" in v or "spoof" in v), 0)
            self.loaded = True
            self.load_error = None
            self.last_status = "ready"
            return True
        except Exception as exc:
            self.loaded = False
            self.model = None
            self.extractor = None
            self.load_error = f"Failed to load audio deepfake model '{self.repo_id}': {exc}"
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
            "id": "audio_deepfake_detector",
            "model_name": "Wav2Vec2 Synthetic Speech Detector V2",
            "task": "audio_deepfake_detection",
            "modality": "audio",
            "role": "synthetic_speech_classifier_lazy",
            "architecture": "Wav2Vec2ForSequenceClassification (16 kHz mono)",
            "version": self.version,
            "weight_source": f"https://huggingface.co/{self.repo_id}",
            "license": "Apache-2.0",
            "supported_formats": sorted(e.lstrip(".").upper() for e in ALLOWED_AUDIO_EXTENSIONS),
            "preprocessing": "Decode -> mono -> resample 16 kHz float32 -> sliding 4s windows (2s hop)",
            "hardware_requirements": "CPU (>=4 GB cloud RAM recommended) or CUDA GPU; weights 360.8 MB",
            "memory_requirements": {"weights_mb": 360.8, "estimated_runtime_delta_mb": 620, "recommended_container_mb": 4096},
            "model_status": "available_lazy" if ENABLE_V2_LAZY_MODELS else "disabled_resource_limit",
            "runtime_status": inf_status,
            "process_rss_mb": get_runtime_memory_mb(),
            "loaded": self.loaded,
            "inference_ready": bool(self.loaded and self.model is not None),
            "inference_status": inf_status,
            "error": self.load_error,
            "limitations": [
                "Detects acoustic artifacts typical of synthetic speech — NOT speech-to-text (Whisper is never used as authenticity evidence).",
                "Very short (<0.8s), silent, heavily compressed, or music-only clips yield INCONCLUSIVE.",
                "Modern zero-shot voice cloners and telephony/codec degradation can shift scores substantially.",
                "Evaluated alternative families (AASIST / RawNet2) are not bundled; Wav2Vec2-V2 is the sole active Apache-2.0 checkpoint.",
            ],
        }

    def _score_segment(self, seg: np.ndarray) -> float:
        import torch

        inputs = self.extractor(seg, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=0).cpu().tolist()
        del inputs, logits
        return float(probs[self.fake_idx]) if self.fake_idx < len(probs) else 0.0

    def analyze_audio(self, audio_path: Path, out_dir: Path, max_segments: int = 12) -> dict[str, Any]:
        t0 = time.perf_counter()
        y, audio_meta = _load_audio_mono_16k(audio_path)
        acoustic = _compute_acoustic_features(y, TARGET_SR)
        wave_path, spec_path = _render_waveform_and_spectrogram(y, out_dir, TARGET_SR)

        dur = audio_meta["duration_seconds"]
        too_short = dur < 0.8
        is_silent = acoustic["is_mostly_silent"]

        model_ready = self.ensure_loaded()
        aasist_res: dict[str, Any] | None = None
        if not is_silent and not too_short:
            aasist_res = self.aasist.analyze_waveform(y, max_segments=max_segments)
        segments: list[dict[str, Any]] = []
        seg_scores: list[float] = []

        if model_ready and not is_silent and not too_short:
            win_len = 4 * TARGET_SR
            hop_len = 2 * TARGET_SR
            if len(y) <= win_len:
                starts = [0]
            else:
                starts = list(range(0, max(1, len(y) - win_len + 1), hop_len))
                if len(starts) > max_segments:
                    step = len(starts) / float(max_segments)
                    starts = [starts[int(i * step)] for i in range(max_segments)]
            for s in starts:
                e = min(len(y), s + win_len)
                seg = y[s:e]
                seg_rms = float(np.sqrt(np.mean(seg ** 2)))
                if seg_rms < 0.004:
                    segments.append({
                        "start_sec": round(s / float(TARGET_SR), 2),
                        "end_sec": round(e / float(TARGET_SR), 2),
                        "synthetic_score": None,
                        "label": "silent_skipped",
                        "suspicious": False,
                    })
                    continue
                p_fake = self._score_segment(seg)
                seg_scores.append(p_fake)
                segments.append({
                    "start_sec": round(s / float(TARGET_SR), 2),
                    "end_sec": round(e / float(TARGET_SR), 2),
                    "synthetic_score": round(p_fake, 4),
                    "label": "synthetic" if p_fake >= 0.5 else "human",
                    "suspicious": bool(p_fake >= 0.65),
                })

        suspicious_segments = [seg for seg in segments if seg["suspicious"]]

        engine_used = None
        active_model_name = "Wav2Vec2 Synthetic Speech Detector V2"
        active_model_version = self.version
        active_weight_source = f"https://huggingface.co/{self.repo_id}"
        active_license = "Apache-2.0"
        active_segments = segments
        active_suspicious = suspicious_segments
        domain_caveat = (
            "Audio anti-spoofing is NOT universal: modern zero-shot voice cloners, telephony codecs, "
            "heavy noise, and AI-generated music can evade or trigger speech anti-spoofing models."
        )

        if is_silent:
            verdict = "INCONCLUSIVE"
            agg_score = None
            reasoning = "Recording is mostly silent or below energy threshold (RMS < 0.005). Cannot assess speech authenticity."
        elif too_short:
            verdict = "INCONCLUSIVE"
            agg_score = None
            reasoning = f"Audio duration ({dur:.2f}s) is too short (< 0.8s) for reliable synthetic-speech classification."
        elif model_ready and seg_scores:
            engine_used = "wav2vec2_v2"
            agg_score = round(float(0.55 * np.median(seg_scores) + 0.45 * np.mean(seg_scores)), 4)
            if agg_score >= 0.65:
                verdict = "LIKELY SYNTHETIC / AI-GENERATED AUDIO"
                reasoning = (
                    f"Wav2Vec2 anti-spoofing classifier scored aggregated synthetic probability at {agg_score:.3f} "
                    f"across {len(seg_scores)} speech segment(s) ({len(suspicious_segments)} segment(s) ≥ 0.65)."
                )
            elif agg_score <= 0.35:
                verdict = "LIKELY HUMAN-RECORDED AUDIO"
                reasoning = (
                    f"Wav2Vec2 anti-spoofing classifier scored aggregated synthetic probability at {agg_score:.3f} "
                    f"across {len(seg_scores)} speech segment(s). Note: novel voice cloners can evade acoustic detectors."
                )
            else:
                verdict = "INCONCLUSIVE"
                reasoning = (
                    f"Borderline or mixed acoustic predictions across segments (aggregated score {agg_score:.3f}). "
                    "Manual review recommended."
                )
        elif aasist_res and aasist_res.get("status") == "completed" and aasist_res.get("spoof_probability") is not None:
            engine_used = "aasist_onnx"
            active_model_name = "AASIST Speech Anti-Spoofing (ONNX Runtime)"
            active_model_version = aasist_res["model_version"]
            active_weight_source = "https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST (aasist.onnx)"
            active_license = "MIT (clovaai/aasist, NAVER Corp.)"
            active_segments = aasist_res.get("segments", [])
            active_suspicious = aasist_res.get("suspicious_segments", [])
            agg_score = float(aasist_res["spoof_probability"])
            domain_caveat = aasist_res.get("domain_caveat", domain_caveat)
            if agg_score >= 0.65:
                verdict = "LIKELY SPOOFED SPEECH (LAB MODEL)"
                reasoning = (
                    f"MIT AASIST ONNX (1.54 MB, no PyTorch) scored aggregated spoof probability at {agg_score:.3f} "
                    f"across {len([s for s in active_segments if s.get('synthetic_score') is not None])} window(s). "
                    "IMPORTANT: AASIST is strong on lab ASVspoof2019_LA (0.83% EER) but weak on real-world InTheWild (43.01% EER) — "
                    "do NOT treat this as universal proof of AI-generated audio."
                )
            elif agg_score <= 0.35:
                verdict = "LIKELY BONA FIDE SPEECH (LAB MODEL)"
                reasoning = (
                    f"MIT AASIST ONNX (1.54 MB, no PyTorch) scored aggregated spoof probability at {agg_score:.3f} "
                    f"(bona fide {1.0 - agg_score:.3f}). IMPORTANT: low spoof score does NOT guarantee real-world authenticity "
                    "(InTheWild EER: 43.01%, DeepVoice EER: 46.02%)."
                )
            else:
                verdict = "INCONCLUSIVE"
                reasoning = (
                    f"Borderline AASIST ONNX spoof score ({agg_score:.3f}). Given the lab-vs-real-world EER gap "
                    "(0.83% ASVspoof2019_LA vs. 43.01% InTheWild), this recording is marked INCONCLUSIVE."
                )
        else:
            verdict = "INCONCLUSIVE"
            agg_score = None
            reasoning = self.load_error or "Pretrained audio deepfake models unavailable; acoustic features and spectrograms generated only."

        final_status = (
            "completed"
            if (engine_used is not None and not is_silent and not too_short)
            else ("inconclusive_input" if (is_silent or too_short) else "partial_model_unavailable")
        )

        if audio_meta.get("truncated_to_max_seconds"):
            reasoning += f" (Analyzed first {int(audio_meta['max_duration_cap_seconds'])}s of {audio_meta['original_duration_seconds']}s recording to stay within 1 GB container memory.)"

        forensic_structure = {
            "overall_assessment": verdict,
            "authenticity_status": "NOT ESTABLISHED",
            "model_prediction": (
                f"{active_model_name} ({engine_used})"
                if engine_used
                else "No acoustic classifier verdict produced"
            ),
            "measured_score_label": (
                "Uncalibrated AASIST lab spoof score (ASVspoof2019-trained — NOT real-world probability)"
                if engine_used == "aasist_onnx"
                else ("Aggregated Wav2Vec2 synthetic score" if engine_used == "wav2vec2_v2" else "Score unavailable")
            ),
            "measured_score_value": agg_score,
            "domain_status": "LAB_BENCHMARK_MODEL" if engine_used == "aasist_onnx" else ("INPUT_INSUFFICIENT" if (is_silent or too_short) else "MODEL_UNAVAILABLE"),
            "evidence_observed": [
                f"Decoded via {audio_meta['decoder']}: {audio_meta['duration_seconds']}s analyzed @ 16 kHz mono (orig {audio_meta['original_sample_rate']} Hz, {audio_meta['original_channels']} ch).",
                f"Acoustic features: RMS={acoustic['rms_energy']}, peak={acoustic['peak_amplitude']}, silence={acoustic['silence_ratio']*100:.1f}%, centroid={acoustic['spectral_centroid_hz']} Hz.",
                f"Windows scored: {len([s for s in active_segments if s.get('synthetic_score') is not None])}, flagged (>= 0.65): {len(active_suspicious)}.",
                *( [f"Recording exceeded 60s cap; analyzed first 60s of {audio_meta['original_duration_seconds']}s."] if audio_meta.get("truncated_to_max_seconds") else [] ),
            ],
            "scope_and_limitations": [
                domain_caveat,
                "AASIST published EER: 0.83% ASVspoof2019_LA (lab) vs. 12.35% ASVspoof2021_LA vs. 43.01% InTheWild vs. 46.02% DeepVoice.",
                "Never uses speech-to-text transcripts (Whisper/ASR) as authenticity evidence.",
                "Very short (<0.8s), silent, heavily compressed, or music-only clips yield INCONCLUSIVE.",
            ],
            "does_not_establish": [
                "Does NOT prove that a recording is authentic human speech or definitively AI-generated.",
                "Does NOT reliably detect all modern zero-shot voice cloners, telephony codecs, or AI-generated music.",
                "Segments past 60s (if truncated) were not analyzed in this pass.",
            ],
        }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gc.collect()
        return {
            "status": final_status,
            "engine_used": engine_used,
            "authenticity_status": "NOT ESTABLISHED",
            "model_name": active_model_name,
            "model_version": active_model_version,
            "weight_source": active_weight_source,
            "license": active_license,
            "final_verdict": verdict,
            "synthetic_audio_score": agg_score,
            "reasoning": reasoning,
            "domain_caveat": domain_caveat,
            "forensic_structure": forensic_structure,
            "aasist_onnx": aasist_res,
            "audio_metadata": audio_meta,
            "acoustic_features": acoustic,
            "waveform_rel_path": _to_rel(wave_path),
            "waveform_url": f"/media/{_to_rel(wave_path)}" if _to_rel(wave_path) else None,
            "spectrogram_rel_path": _to_rel(spec_path),
            "spectrogram_url": f"/media/{_to_rel(spec_path)}" if _to_rel(spec_path) else None,
            "segments": active_segments,
            "suspicious_segments": active_suspicious,
            "limitations": (aasist_res.get("limitations") if engine_used == "aasist_onnx" and aasist_res else self.metadata_dict()["limitations"]),
            "inference_ms": elapsed_ms,
        }
