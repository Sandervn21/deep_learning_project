"""Collect the ORIGINAL MSTAR images for the API comparison (api_compare.py --images original).

The MSTAR CDs come with an official JPG next to every radar file (HBxxxxx.JPG). Those are
copied unchanged, at their original size (128x128, 158x158 or 192x193 depending on the
vehicle type) - no cropping, no rescaling.

Exception: the CD "MSTAR_PUBLIC_TARGETS_CHIPS_T72_BMP2_BTR70_SLICY" has no JPGs. For
those images (T72, BMP2, BTR70) a JPG is made from the raw radar file in the same way
as the official ones look: per-image contrast, brightness = magnitude ^ 0.7, the
brightest ~0.7% of pixels white. (These numbers were measured by comparing official
JPGs with their raw files.) Which images were made this way is saved in
results/api_images_original.json, so the difference can be checked afterwards.

Run from the project folder:
    python src/export_api_images.py --raw ~/Downloads --crop
With --crop the same images are also saved cut exactly like our CNN gets them
(data/processed/api_images_crop88/, 88x88 PNG) - used by api_compare.py --images crop88.
Needs results/api_subset.json (made by api_compare.py) and results/fewshot_k1_s0.json.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="~/Downloads", help="folder that contains the MSTAR_PUBLIC_* folders")
ap.add_argument("--data", default="data/processed/mstar_afrl.npz")
ap.add_argument("--crop", action="store_true",
                help="also cut every image exactly as our CNN gets it: centre 128x128 "
                     "(as prepare_afrl.py), then centre 88x88 (as model_new.py). "
                     "Pixel values stay those of the JPG; no rescaling or enlarging.")
args = ap.parse_args()
args.out = "data/processed/api_images_original"
CROP_DIR = Path("data/processed/api_images_crop88")

GAMMA, SATURATED = 0.7, 0.007
root = Path(args.raw).expanduser()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
d = np.load(args.data)
names = [str(n) for n in d["names"]]
name_to_i = {n: i for i, n in enumerate(names)}
wanted = json.load(open("results/api_subset.json"))["names"]
wanted += json.load(open("results/fewshot_k1_s0.json"))["train_images"]


def read_raw(path):
    b = path.read_bytes()
    end = b.find(b"[EndofPhoenixHeader]")
    h = {}
    for line in b[:end].decode("ascii", "ignore").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            h[k.strip()] = v.strip()
    r, c = int(h["NumberOfRows"]), int(h["NumberOfColumns"])
    off = int(h["PhoenixHeaderLength"]) + int(h.get("native_header_length", 0))
    return np.frombuffer(b, ">f4", r * c, off).reshape(r, c)


log = {}
for n in wanted:
    i = name_to_i[n]
    src = root / n
    jpgs = [f for f in src.parent.iterdir() if f.stem == src.name.split(".")[0] and f.suffix.lower() == ".jpg"]
    dst = out / f"{i:05d}.jpg"
    if jpgs:
        shutil.copyfile(jpgs[0], dst)
        how = "official MSTAR JPG"
    else:
        m = read_raw(src)
        q = np.quantile(m, 1 - SATURATED)
        img = np.clip(255 * (m / q) ** GAMMA, 0, 255).astype(np.uint8)
        Image.fromarray(img).save(dst, quality=95)
        how = "made from raw file (no JPG on this CD)"
    log[str(i)] = {"name": n, "source": how, "size": list(Image.open(dst).size)}
    if args.crop:
        CROP_DIR.mkdir(parents=True, exist_ok=True)
        a = np.asarray(Image.open(dst).convert("L"))
        h, w = a.shape
        t, l = (h - 128) // 2, (w - 128) // 2              # = centre_crop in prepare_afrl.py
        a = a[t:t + 128, l:l + 128][20:108, 20:108]          # = centre 88 in model_new.py
        Image.fromarray(a).save(CROP_DIR / f"{i:05d}.png")   # PNG: no extra compression loss

json.dump(log, open("results/api_images_original.json", "w"), indent=2)
kinds = [v["source"] for v in log.values()]
print(f"{len(log)} images in {out}/: {kinds.count('official MSTAR JPG')} official JPGs, "
      f"{len(kinds) - kinds.count('official MSTAR JPG')} made from raw files")
