#!/usr/bin/env python3
"""Map generator/label layout across OwensLab/CommunityForensics-Eval using datasets-server."""

import json
import urllib.request

print("=== PROBING OwensLab/CommunityForensics-Eval LAYOUT (51,836 rows) ===")
base = "https://datasets-server.huggingface.co/rows?dataset=OwensLab%2FCommunityForensics-Eval&config=default&split=CompEval"
for offset in range(0, 51836, 1500):
    try:
        with urllib.request.urlopen(f"{base}&offset={offset}&length=1", timeout=15) as r:
            d = json.loads(r.read().decode())
        row = d["rows"][0]["row"]
        print(
            f"offset={offset:5d} | label={row['label']} | model={row['model_name']:28s} "
            f"| real_src={row['real_source']:10s} | arch={row['architecture']:10s} | res={row['resolution']} | mode={row['mode']}"
        )
    except Exception as exc:
        print(f"offset={offset:5d} | ERR: {exc}")

print("\n=== CHECKING OwensLab/CommunityForensics METADATA FILES ===")
try:
    with urllib.request.urlopen("https://huggingface.co/api/datasets/OwensLab/CommunityForensics/tree/main/data/metadata", timeout=15) as r:
        items = json.loads(r.read().decode())
    for it in items:
        print(" ", it.get("path"), it.get("size"))
except Exception as exc:
    print("  ERR:", exc)

print("\n=== CHECKING OTHER OPEN STREAMABLE AI-IMAGE BENCHMARKS (HF) ===")
for repo in ["OwensLab/CommunityForensics-Eval", "bitmind/bm-eidon-image", "Hemg/AI-Generated-vs-Real-Images-Datasets", "Parveshiiii/AI-vs-Real", "prithivMLmods/AI-vs-Deepfake-vs-Real"]:
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=10) as r:
            d = json.loads(r.read().decode())
        print(f"  [OK] {repo} | gated={d.get('gated')} | lic={(d.get('cardData') or {}).get('license')}")
    except Exception as exc:
        print(f"  [ERR] {repo}: {exc}")
