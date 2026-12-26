#!/usr/bin/env python3
import sys
from pathlib import Path
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.forgery_detector import ForgeryDetector
from backend.models.ai_generated_detector import AIGeneratedDetector

fd = ForgeryDetector()
ad = AIGeneratedDetector()
print("=== ACTIVE MODELS ===")
print("CASIA :", fd.version, "| arch:", fd.arch, "| T:", fd.temperature, "| path:", fd.model_path)
print("CIFAKE:", ad.version, "| arch:", ad.arch, "| T:", ad.temperature, "| norm:", ad.norm_mean, ad.norm_std)

# Check user uploads + D_cifake_real
cases = [
    ("WhatsApp_2.32 (728x1600)", ROOT / "runtime/uploads/TPX-756800B871/original.jpeg"),
    ("WhatsApp_2.29 (900x1600)", ROOT / "runtime/uploads/TPX-6A9C009067/original.jpeg"),
    ("test1.png (1197x1314)", ROOT / "runtime/uploads/TPX-06CAD41323/original.png"),
    ("dbms_poster (1024x1536)", ROOT / "runtime/uploads/TPX-9D97F54E62/original.jpeg"),
    ("D_cifake_real (32x32)", ROOT / "runtime/demo_samples/D_cifake_real.jpg"),
    ("E_cifake_fake (32x32)", ROOT / "runtime/demo_samples/E_cifake_fake.jpg"),
    ("A_casia_auth (384x256)", ROOT / "runtime/demo_samples/A_casia_authentic.jpg"),
    ("B_casia_splice (800x521)", ROOT / "runtime/demo_samples/B_casia_splicing.png"),
]

print("\n=== RAW LOGITS / RESIZE vs CENTER-CROP vs LETTERBOX TRACE ===")
for name, fp in cases:
    if not fp.exists():
        print("MISSING:", fp)
        continue
    im = ImageOps.exif_transpose(Image.open(fp)).convert("RGB")
    w, h = im.size
    # Current direct Resize(224,224)
    inp_r = fd.transform(im).unsqueeze(0)
    with torch.no_grad():
        lg_r = fd.model(inp_r)[0].numpy()
    r_cur = fd.predict(im, want_cam=False)
    # CenterCrop square
    side = min(w, h)
    x0, y0 = (w - side) // 2, (h - side) // 2
    r_cc = fd.predict(im.crop((x0, y0, x0 + side, y0 + side)), want_cam=False)
    # Letterbox pad
    r_pad = fd.predict(ImageOps.pad(im, (max(w, h), max(w, h)), color=(128, 128, 128)), want_cam=False)
    # CIFAKE direct
    inp_ai = ad.transform(im).unsqueeze(0)
    with torch.no_grad():
        lg_ai = ad.model(inp_ai)[0].numpy()
    r_ai = ad.predict(im)
    print(f"{name:26s} | ratio={w/h:.2f} | CASIA logits=[{lg_r[0]:+.2f},{lg_r[1]:+.2f}] cal={r_cur['score']:.3f} raw={r_cur['raw_score']:.3f} (cc={r_cc['score']:.3f} pad={r_pad['score']:.3f}) | CIFAKE logits=[{lg_ai[0]:+.2f},{lg_ai[1]:+.2f}] cal={r_ai['score']:.3f} raw={r_ai['raw_score']:.3f} dsc={r_ai['downscaled_from']}")
