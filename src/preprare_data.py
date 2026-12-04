import re
from pathlib import Path
import numpy as np
from PIL import Image

RAW = Path("data/kaggle/raw/Padded_imgs")
SIZE = 128      # resize 368x368 -> 128x128, then Chen's 88x88 crops later
GAP = 10        # frames further apart than this start a new group
rng = np.random.default_rng(42)

classes = sorted(d.name for d in RAW.iterdir() if d.is_dir())
EXT = {".png", ".jpg", ".jpeg", ".tif"}

# 1. Collect files and assign group ids
paths, labels, groups = [], [], []
g = 0
for label, c in enumerate(classes):
    items = []
    for p in (RAW / c).iterdir():
        if p.suffix.lower() in EXT:
            m = re.match(r"(.*?)(\d+)$", p.stem)
            items.append((m.group(1), int(m.group(2)), p))
    items.sort(key=lambda t: (t[0], t[1]))
    prev = None
    for prefix, num, p in items:
        if prev is None or prefix != prev[0] or num - prev[1] > GAP:
            g += 1
        paths.append(p); labels.append(label); groups.append(g)
        prev = (prefix, num)
labels, groups = np.array(labels), np.array(groups)

# 2. Pick whole groups until a fraction of the images is reached (per class)
def pick(pool, frac):
    chosen = np.zeros(len(labels), dtype=bool)
    for label in range(len(classes)):
        idx = pool[labels[pool] == label]
        n, target = 0, frac * len(idx)
        for gid in rng.permutation(np.unique(groups[idx])):
            if n >= target: break
            members = idx[groups[idx] == gid]
            chosen[members] = True
            n += len(members)
    return chosen

all_idx = np.arange(len(labels))
is_test = pick(all_idx, 0.47)
is_val = pick(all_idx[~is_test], 0.20)
split = np.where(is_test, "test", np.where(is_val, "val", "train"))

# 3. Load, resize, save
def load(p):
    im = Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im)

X = np.stack([load(p) for p in paths]).astype("uint8")
Path("data/processed").mkdir(parents=True, exist_ok=True)
np.savez_compressed("data/processed/mstar_kaggle.npz", X=X, y=labels,
                    split=split, groups=groups, classes=np.array(classes))

# 4. Sanity checks
print("groups:", len(np.unique(groups)), "| X shape:", X.shape)
for s in ["train", "val", "test"]:
    print(s, np.bincount(labels[split == s], minlength=len(classes)))
overlap = set(groups[split == "train"]) & set(groups[split == "test"])
print("groups in both train and test:", len(overlap))