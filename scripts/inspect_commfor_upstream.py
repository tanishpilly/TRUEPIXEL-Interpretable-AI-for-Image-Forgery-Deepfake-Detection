#!/usr/bin/env python3
"""Inspect upstream Community-Forensics preprocessing + HF eval dataset metadata."""

import json
import re
import urllib.request

print("=== 1. UPSTREAM COMMUNITY-FORENSICS PREPROCESSING & LABELS ===")
gh_urls = {
    "dataloader.py": "https://raw.githubusercontent.com/JeongsooP/Community-Forensics/main/dataloader.py",
    "models.py": "https://raw.githubusercontent.com/JeongsooP/Community-Forensics/main/models.py",
    "README.md": "https://raw.githubusercontent.com/JeongsooP/Community-Forensics/main/README.md",
}

for name, url in gh_urls.items():
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            text = r.read().decode("utf-8", errors="replace")
        print(f"\n--- {name} ({len(text)} chars) ---")
        if name == "dataloader.py":
            # Extract determine_resize_crop_sizes and eval transform lines
            for pattern in [
                r"(def determine_resize_crop_sizes[\s\S]*?(?=\ndef |\nclass |\Z))",
                r"(def get_transform[\s\S]*?(?=\ndef |\nclass |\Z))",
                r"(transforms\.Compose[\s\S]{0,600})",
            ]:
                for m in re.finditer(pattern, text):
                    snippet = m.group(1)[:1800]
                    print(snippet)
                    print("  [...]")
            # Also show lines mentioning normalize / interpolation / crop / label / real / fake
            print("--- key lines in dataloader.py ---")
            for idx, line in enumerate(text.splitlines(), 1):
                if any(k in line.lower() for k in ["resize(", "centercrop", "normalize", "bicubic", "bilinear", "antialias", "real:0", "label", "crop_size", "resize_size", "input_size", "determine_resize"]):
                    print(f"L{idx}: {line}")
        elif name == "models.py":
            print(text[:2500])
        elif name == "README.md":
            for idx, line in enumerate(text.splitlines(), 1):
                if any(k in line.lower() for k in ["commfor-model-384", "sigmoid", "label", "real", "fake", "resize", "crop", "preprocess", "eval", "license", "0", "1"]):
                    print(f"L{idx}: {line}")
    except Exception as exc:
        print(f"[ERR] {name}: {exc}")

print("\n=== 2. HF MODEL CARD: OwensLab/commfor-model-384 ===")
try:
    with urllib.request.urlopen("https://huggingface.co/OwensLab/commfor-model-384/raw/main/README.md", timeout=15) as r:
        print(r.read().decode("utf-8", errors="replace")[:3500])
except Exception as exc:
    print(f"[ERR] model card: {exc}")

print("\n=== 3. HF EVAL DATASET METADATA (NO DATA DOWNLOADED) ===")
ds_repos = [
    "OwensLab/CommunityForensics-Eval",
    "Lunahera/genimagepp",
    "HorizonTEL/AIGIBench",
]
for repo in ds_repos:
    url = f"https://huggingface.co/api/datasets/{repo}"
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            d = json.loads(r.read().decode())
        sibs = [s.get("rfilename") for s in (d.get("siblings") or []) if not s.get("rfilename", "").startswith(".")]
        lic = (d.get("cardData") or {}).get("license")
        print(f"\n[OK] {repo} | gated={d.get('gated')} | private={d.get('private')} | lic={lic}")
        print(f"     files ({len(sibs)}): {sibs[:15]}")
    except Exception as exc:
        print(f"\n[ERR] {repo}: {exc}")
