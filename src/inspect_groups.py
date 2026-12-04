import re
from pathlib import Path
import numpy as np
from PIL import Image

RAW = Path("data/kaggle/raw/Padded_imgs")
GAP = 10
classes = sorted(d.name for d in RAW.iterdir() if d.is_dir())

def number(p):
    return int(re.search(r"\d+", p.stem).group())

def load(p):
    im = Image.open(p).convert("L").resize((64, 64), Image.BILINEAR)
    return np.asarray(im, dtype=float).ravel()

rng = np.random.default_rng(0)
for c in classes:
    files = [p for p in (RAW / c).iterdir()
             if p.suffix.lower() == ".jpg" and "copy" not in p.stem.lower()]
    files.sort(key=number)
    nums = np.array([number(p) for p in files])
    gaps = np.diff(nums)

    print(f"\n{c}: {len(files)} images")
    starts = np.r_[0, np.where(gaps > GAP)[0] + 1]
    ends = np.r_[starts[1:], len(nums)]
    for s, e in zip(starts, ends):
        print(f"  group: numbers {nums[s]}-{nums[e-1]}, size {e-s}")
    print("  5 largest gaps between numbers:", sorted(gaps)[-5:])

    # similarity of neighbours (lag = steps in the sorted order) vs random pairs
    X = np.stack([load(p) for p in files])
    def corr(i, j):
        return np.corrcoef(X[i], X[j])[0, 1]
    for lag in [1, 2, 5, 10, 20]:
        v = [corr(i, i + lag) for i in range(len(X) - lag)]
        print(f"  lag {lag}: mean pixel correlation {np.mean(v):.3f}")
    r = [corr(*rng.choice(len(X), 2, replace=False)) for _ in range(300)]
    print(f"  random pairs: mean pixel correlation {np.mean(r):.3f}")