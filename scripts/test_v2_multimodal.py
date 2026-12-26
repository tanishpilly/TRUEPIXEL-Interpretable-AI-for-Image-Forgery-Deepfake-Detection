"""
TRUEPIXEL V2 — Automated Multimodal & Regression Test Suite.

Tests real FastAPI endpoints, c2pa-python provenance, localization clustering,
generator attribution (including unsupported-generator & disabled-model cases),
video forensics (valid MP4, short 2-frame MP4, invalid/unsupported), audio
forensics (mono 16k WAV, stereo 44.1k WAV, silent WAV, very short WAV, invalid),
PDF export for multimodal dossiers, and existing V1 endpoints.

Uses FastAPI TestClient against a temporary isolated runtime directory so
existing production/local investigation records are NEVER touched.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Disable heavy HF weight auto-download unless explicitly opted in via env
# (set TRUEPIXEL_TEST_REAL_HF=1 to run live downloaded pretrained inference)
REAL_HF = os.getenv("TRUEPIXEL_TEST_REAL_HF", "0") == "1"
if not REAL_HF:
    os.environ["TRUEPIXEL_ENABLE_V2_MODELS"] = "0"

# Isolate runtime DB & uploads in temp dir for clean, safe testing
_TMP_RUNTIME = tempfile.mkdtemp(prefix="tpx_v2_test_")
os.environ["TRUEPIXEL_RUNTIME_DIR"] = _TMP_RUNTIME
os.environ["TRUEPIXEL_DB_PATH"] = str(Path(_TMP_RUNTIME) / "test.db")
os.environ["TRUEPIXEL_SAMPLES_DIR"] = str(PROJECT_ROOT / "runtime" / "samples")

from fastapi.testclient import TestClient  # noqa: E402
from backend.forensic.localization import build_candidate_localization  # noqa: E402
from backend.forensic.provenance import verify_c2pa_bytes, verify_synthid_availability  # noqa: E402
from backend.main import app  # noqa: E402


def _make_jpeg_bytes(w=256, h=256) -> bytes:
    arr = np.random.randint(40, 210, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_mp4_bytes(num_frames=18, fps=6, w=240, h=180) -> bytes:
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for i in range(num_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (30 + (i * 8) % 180, 70, 120)
        cv2.circle(frame, (40 + (i * 7) % 160, 90), 22, (220, 200, 160), -1)
        vw.write(frame)
    vw.release()
    data = Path(path).read_bytes()
    Path(path).unlink(missing_ok=True)
    return data


def _make_wav_bytes(duration_sec=2.0, sr=16000, channels=1, freq=440.0, amp=0.4) -> bytes:
    n = max(1, int(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    sig = amp * np.sin(2.0 * np.pi * freq * t)
    if channels > 1:
        sig = np.column_stack([sig] * channels).flatten()
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def run_all() -> dict:
    results: list[tuple[str, bool, str]] = []
    client = TestClient(app)

    def check(name: str, cond: bool, detail: str = ""):
        results.append((name, bool(cond), detail))
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))

    # 1. Existing V1 Health & Models Status
    r = client.get("/api/health")
    h = r.json()
    check("V1 /api/health", r.status_code == 200 and h["forgery_model_loaded"] and h["commfor_model_loaded"], f"v={h.get('version')}")

    r = client.get("/api/models/status")
    check("V1 /api/models/status", r.status_code == 200 and len(r.json().get("models", [])) == 3)

    # 2. Central Model Registry
    r = client.get("/api/models/registry")
    reg = r.json()
    ids = {m["id"] for m in reg.get("models", [])}
    check(
        "V2 /api/models/registry",
        r.status_code == 200 and {"commfor_ai_detector", "forgery_detector", "ai_generated_detector", "generator_attribution", "video_deepfake_detector", "videomae_spatiotemporal_detector", "audio_deepfake_detector", "aasist_onnx_detector", "opencv_yunet_face", "c2pa_verifier", "synthid_verifier", "yolo_face_object_tracker"}.issubset(ids),
        f"total={reg.get('summary', {}).get('total_registered')}",
    )
    aasist = next(m for m in reg["models"] if m["id"] == "aasist_onnx_detector")
    check("V2 AASIST ONNX detector ready (no PyTorch)", aasist["loaded"] is True and aasist["inference_status"] == "inference_ready", aasist["version"])
    yunet = next(m for m in reg["models"] if m["id"] == "opencv_yunet_face")
    check("V2 YuNet ONNX face detector ready", yunet["loaded"] is True and yunet["inference_status"] == "inference_ready", yunet["version"])
    vmae = next(m for m in reg["models"] if m["id"] == "videomae_spatiotemporal_detector")
    check("V2 VideoMAE registered (spatiotemporal=True)", vmae.get("spatiotemporal_architecture") is True, vmae["inference_status"])
    r_cl = client.post("/api/system/cleanup-media?retention_days=7")
    check("V2 /api/system/cleanup-media", r_cl.status_code == 200 and "reclaimed_mb" in r_cl.json())
    yolo = next(m for m in reg["models"] if m["id"] == "yolo_face_object_tracker")
    check("V2 Registry YOLO honesty", yolo["role"] == "optional_not_for_ai_detection")
    synth = verify_synthid_availability()
    check("V2 SynthID honest unavailable", synth["supported"] is False and synth["status"] == "unavailable")

    # 3. Provenance & C2PA (missing creds, fake marker string)
    jpg = _make_jpeg_bytes()
    p_absent = verify_c2pa_bytes(jpg, ".jpg")
    check("V2 C2PA absent JPEG", p_absent["status"] == "absent", f"lib={p_absent['library_available']} v={p_absent['library_version']}")
    p_fake = verify_c2pa_bytes(jpg + b"c2pa fake marker", ".jpg")
    check("V2 C2PA rejects raw string spoof", p_fake["status"] != "valid_signed", f"status={p_fake['status']}")

    # 4. Multi-signal Localization clustering
    loc = build_candidate_localization([
        {"test_name": "noise", "suspicious_regions": [{"x": 0.2, "y": 0.2, "w": 0.2, "h": 0.2, "peak_intensity": 0.8, "area_ratio": 0.04}]},
        {"test_name": "copy_move", "suspicious_regions": [{"x": 0.22, "y": 0.22, "w": 0.2, "h": 0.2, "peak_intensity": 0.9, "area_ratio": 0.04}]},
    ])
    check("V2 Localization merge + honesty", loc["region_count"] == 1 and loc["regions"][0]["support_count"] == 2 and not loc["supervised_segmentation_available"])

    # 5. Generator Attribution
    r = client.post("/api/analyze/generator-attribution", files={"file": ("test.jpg", jpg, "image/jpeg")})
    ga = r.json()
    check(
        "V2 Generator Attribution valid JPEG",
        r.status_code == 200 and ga["modality"] == "generator_attribution" and ("final_verdict" in ga),
        f"status={ga.get('status')} verdict={ga.get('final_verdict')} score={ga.get('primary_score')}",
    )
    r_bad = client.post("/api/analyze/generator-attribution", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
    check("V2 Generator Attribution invalid image 400", r_bad.status_code == 400)

    # Unsupported generator PNG metadata -> UNKNOWN / INCONCLUSIVE
    png_buf = io.BytesIO()
    from PIL.PngImagePlugin import PngInfo
    pi = PngInfo()
    pi.add_text("Software", "Midjourney v6.1")
    Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)).save(png_buf, format="PNG", pnginfo=pi)
    r_mj = client.post("/api/analyze/generator-attribution", files={"file": ("mj.png", png_buf.getvalue(), "image/png")})
    mj_d = r_mj.json()
    check(
        "V2 Generator Attribution Midjourney -> UNKNOWN",
        r_mj.status_code == 200 and "UNKNOWN" in mj_d.get("final_verdict", ""),
        f"hints={mj_d.get('result', {}).get('metadata_hints')}",
    )

    # 6. Video Forensics
    mp4 = _make_mp4_bytes(num_frames=18)
    r = client.post("/api/analyze/video?max_frames=8", files={"file": ("clip.mp4", mp4, "video/mp4")})
    vd = r.json()
    check(
        "V2 Video valid MP4",
        r.status_code == 200 and len(vd.get("result", {}).get("frames", [])) >= 4 and vd["result"]["temporal_consistency"]["mean_histogram_correlation"] is not None,
        f"status={vd.get('status')} verdict={vd.get('final_verdict')} frames={len(vd.get('result', {}).get('frames', []))}",
    )
    r_pdf_v = client.post(f"/api/multimodal/{vd['id']}/export?format=pdf")
    dl_v = client.get(r_pdf_v.json()["download_url"])
    check("V2 Video PDF export", dl_v.status_code == 200 and dl_v.content[:5] == b"%PDF-", f"bytes={len(dl_v.content)}")

    short_mp4 = _make_mp4_bytes(num_frames=2)
    r_sv = client.post("/api/analyze/video?max_frames=6", files={"file": ("short.mp4", short_mp4, "video/mp4")})
    check("V2 Video very short -> INCONCLUSIVE", r_sv.status_code == 200 and r_sv.json()["final_verdict"] == "INCONCLUSIVE")

    r_bv = client.post("/api/analyze/video", files={"file": ("bad.mp4", b"corrupt", "video/mp4")})
    check("V2 Video invalid bytes 400", r_bv.status_code == 400)
    r_uv = client.post("/api/analyze/video", files={"file": ("bad.xyz", b"abc", "application/octet-stream")})
    check("V2 Video unsupported ext 400", r_uv.status_code == 400)

    # 7. Audio Forensics
    wav_mono = _make_wav_bytes(duration_sec=3.0, sr=16000, channels=1, amp=0.45)
    r = client.post("/api/analyze/audio", files={"file": ("tone.wav", wav_mono, "audio/wav")})
    ad = r.json()
    check(
        "V2 Audio mono 16k WAV",
        r.status_code == 200 and ad["status"] == "completed" and ad.get("result", {}).get("engine_used") in ("aasist_onnx", "wav2vec2_v2"),
        f"engine={ad.get('result', {}).get('engine_used')} status={ad.get('status')} verdict={ad.get('final_verdict')} score={ad.get('primary_score')}",
    )
    r_pdf_a = client.post(f"/api/multimodal/{ad['id']}/export?format=pdf")
    dl_a = client.get(r_pdf_a.json()["download_url"])
    check("V2 Audio PDF export", dl_a.status_code == 200 and dl_a.content[:5] == b"%PDF-", f"bytes={len(dl_a.content)}")

    wav_stereo = _make_wav_bytes(duration_sec=2.0, sr=44100, channels=2, amp=0.35)
    r_st = client.post("/api/analyze/audio", files={"file": ("stereo44k.wav", wav_stereo, "audio/wav")})
    check("V2 Audio stereo 44.1k resampling", r_st.status_code == 200 and r_st.json()["result"]["audio_metadata"]["original_channels"] == 2)

    wav_sil = _make_wav_bytes(duration_sec=2.0, sr=16000, channels=1, amp=0.0)
    r_sil = client.post("/api/analyze/audio", files={"file": ("silence.wav", wav_sil, "audio/wav")})
    check("V2 Audio silent -> INCONCLUSIVE", r_sil.status_code == 200 and r_sil.json()["final_verdict"] == "INCONCLUSIVE")

    wav_short = _make_wav_bytes(duration_sec=0.25, sr=16000, channels=1, amp=0.4)
    r_sh = client.post("/api/analyze/audio", files={"file": ("short.wav", wav_short, "audio/wav")})
    check("V2 Audio very short -> INCONCLUSIVE", r_sh.status_code == 200 and r_sh.json()["final_verdict"] == "INCONCLUSIVE")

    r_ba = client.post("/api/analyze/audio", files={"file": ("bad.wav", b"notwav", "audio/wav")})
    check("V2 Audio invalid bytes 400", r_ba.status_code == 400)
    r_ua = client.post("/api/analyze/audio", files={"file": ("bad.txt", b"hi", "text/plain")})
    check("V2 Audio unsupported ext 400", r_ua.status_code == 400)

    # 8. Multimodal History & V1 Regression
    r_mh = client.get("/api/multimodal/history")
    check("V2 /api/multimodal/history", r_mh.status_code == 200 and r_mh.json()["total"] >= 5, f"total={r_mh.json().get('total')}")

    r_v1 = client.post("/api/analyze/sample", json={"sample_id": "au_1"})
    v1_d = r_v1.json()
    check(
        "V1 Regression /api/analyze/sample (au_1)",
        r_v1.status_code == 200 and "provenance" in v1_d and "localization" in v1_d and v1_d["final_verdict"] == "REAL IMAGE",
        f"verdict={v1_d.get('final_verdict')} prov={v1_d.get('provenance', {}).get('status')}",
    )

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\nSUMMARY: {passed}/{total} PASSED | REAL_HF={REAL_HF}")
    out_path = PROJECT_ROOT / "reports" / ("v2_test_results_real_hf.json" if REAL_HF else "v2_test_results.json")
    out_path.write_text(json.dumps({"real_hf": REAL_HF, "passed": passed, "total": total, "checks": results}, indent=2), encoding="utf-8")
    return {"passed": passed, "total": total}


if __name__ == "__main__":
    summary = run_all()
    sys.exit(0 if summary["passed"] == summary["total"] else 1)
