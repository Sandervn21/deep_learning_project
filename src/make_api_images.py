"""Save the images for the API comparison with PIL, straight from our own data.

Every image is exactly the array our CNN gets: the centre 88x88 of the 128x128 chip
in data/processed/mstar_afrl.npz (radar magnitude, float). PIL cannot save floats
as PNG/JPG, so the values are mapped linearly to 0-255:
    0 -> black,  UPPER -> white (brighter pixels are clipped to white)
UPPER is ONE fixed number for all images: the 99th percentile of all training pixels
(so ~1% of pixels are white). No log scale, no per-image contrast, no enlarging.
Saved as PNG (lossless).

Images: the fixed subset of 200 test images (results/api_subset.json, 20 per class)
+ the 10 images the K=1 few-shot model was trained on (for the one-shot prompt).

Run from the project folder:
    python src/make_api_images.py
Output: data/processed/api_images/<index>.png  and results/api_images.json
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

DATA = "data/processed/mstar_afrl.npz"
OUT = Path("data/processed/api_images")
CROP, LO = 88, 20                       # centre 88 of 128, as in model_new.py
SUBSET = Path("results/api_subset.json")
FEWSHOT = Path("results/fewshot_k1_s0.json")

d = np.load(DATA)
X, y, split, names = d["X"], d["y"], d["split"], d["names"]
classes = [str(c) for c in d["classes"]]
crop = lambda a: a[..., LO:LO + CROP, LO:LO + CROP]

# 1. the fixed subset: 20 random test images per class (seed 0), made once
if not SUBSET.exists():
    rng = np.random.default_rng(0)
    te = np.where(split == "test")[0]
    idx = np.concatenate([np.sort(rng.choice(te[y[te] == c], 20, replace=False))
                          for c in range(len(classes))])
    idx = idx[rng.permutation(len(idx))]
    json.dump({"indices": idx.tolist(), "names": names[idx].tolist(),
               "labels": [classes[i] for i in y[idx]], "per_class": 20},
              open(SUBSET, "w"), indent=2)
subset = json.load(open(SUBSET))["indices"]
name_to_i = {str(n): i for i, n in enumerate(names)}
examples = [name_to_i[n] for n in json.load(open(FEWSHOT))["train_images"]]

# 2. one fixed upper limit for all images, from the training images only
UPPER = float(np.percentile(crop(X[split == "train"]), 99))

# 3. save
OUT.mkdir(parents=True, exist_ok=True)
for i in subset + examples:
    a = np.clip(crop(X[i]) / UPPER, 0, 1) * 255
    Image.fromarray(a.round().astype(np.uint8), mode="L").save(OUT / f"{i:05d}.png")

json.dump({"upper_limit": UPPER, "rule": "pixel = clip(magnitude / upper_limit, 0, 1) * 255",
           "upper_limit_is": "99th percentile of all training pixels (centre 88x88)",
           "size": [CROP, CROP], "format": "PNG, 8-bit grey",
           "test_images": len(subset), "one_shot_examples": examples},
          open("results/api_images.json", "w"), indent=2)
print(f"{len(subset)} test images + {len(examples)} examples saved in {OUT}/ "
      f"(88x88 PNG, white = magnitude >= {UPPER:.3f})")
