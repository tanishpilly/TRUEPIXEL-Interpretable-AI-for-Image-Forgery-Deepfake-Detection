#!/usr/bin/env python3
import json
import urllib.request

MODELS = [
    "OwensLab/commfor-model-384",
    "OwensLab/commfor-model-224",
    "Organika/sdxl-detector",
    "umm-maybe/AI-image-detector",
    "dima806/ai_vs_real_image_detection",
    "Ateeqq/ai-vs-human-image-detector",
]

print("=== HF PRETRAINED MODEL METADATA CHECK (0 weight bytes downloaded) ===")
for m in MODELS:
    url = f"https://huggingface.co/api/models/{m}?blobs=true"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            d = json.loads(resp.read().decode())
        sibs = d.get("siblings") or []
        wt_bytes = sum(s.get("size") or 0 for s in sibs if s.get("rfilename", "").endswith((".safetensors", ".bin", ".pt", ".pth")))
        files = [s.get("rfilename") for s in sibs if not s.get("rfilename", "").startswith(".")]
        lic = (d.get("cardData") or {}).get("license")
        print(f"  [OK] {m}")
        print(f"       gated={d.get('gated')} | private={d.get('private')} | lic={lic} | weights={wt_bytes/1e6:.1f} MB | downloads={d.get('downloads')}")
        print(f"       files={files[:10]}")
    except Exception as exc:
        print(f"  [ERR] {m} | {exc}")
