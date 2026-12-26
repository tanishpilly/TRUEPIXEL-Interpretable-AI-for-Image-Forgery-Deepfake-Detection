#!/usr/bin/env python3
"""
Metadata-only Hugging Face dataset access & gating check (0 image bytes downloaded).
"""
import json
import urllib.request

REPOS = [
    "OwensLab/CommunityForensics-Small",
    "OwensLab/CommunityForensics-Eval",
    "nebula/GenImage-arrow",
    "jzousz/GenImage",
    "Lunahera/genimagepp",
    "HorizonTEL/AIGIBench",
]

print("=== HUGGING FACE METADATA-ONLY ACCESS CHECK (0 image bytes downloaded) ===")
for r in REPOS:
    url = f"https://huggingface.co/api/datasets/{r}"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            d = json.loads(resp.read().decode())
            print(f"  [OK] {r} | gated={d.get('gated')} | private={d.get('private')} | disabled={d.get('disabled')} | card_license={(d.get('cardData') or {}).get('license')}")
    except Exception as exc:
        print(f"  [UNAVAIL/ERR] {r} | {exc}")
