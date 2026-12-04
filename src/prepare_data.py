import re
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

RAW = Path("data/kaggle/raw/Padded_imgs")
MIRROR = Path("data/mirror/soc")
SIZE = 128        # resize 368x368 -> 128x128, then Chen's 88x88 crops later
BLOCK_GAP = 100   # file numbers further apart than this start a new block
VAL_FRAC = 0.20   # used only if the 17° images form one single block
BUFFER = 20       # images dropped between train and val in that case

classes = sorted(d.name for d in RAW.iterdir() if d.is_dir())
EXT = {".jpg", ".jpeg", ".png", ".tif"}

def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()

def number(p):
    m = re.fullmatch(r"\D*(\d+)", p.stem)
    if m is None:
        raise ValueError(f"Unexpected filename: {p}")
    return int(m.group(1))

def mirror_numbers(folder):
    return {number(p) for p in folder.iterdir() if p.suffix.lower() in EXT}

def blocks_of(nums):
    nums = sorted(nums)
    cuts = [i + 1 for i in range(len(nums) - 1) if nums[i + 1] - nums[i] > BLOCK_GAP]
    return [nums[a:b] for a, b in zip([0] + cuts, cuts + [len(nums)])]

def describe(blocks):
    return ", ".join(f"{b[0]}-{b[-1]} ({len(b)})" for b in blocks)

def split_17(nums):
    """17-degree file numbers -> 'train' / 'val' / 'buffer' per number."""
    nums = sorted(nums)
    blocks = blocks_of(nums)
    out = {}
    if len(blocks) >= 2:                      # smallest block becomes validation
        val_set = set(min(blocks, key=len))
        for n in nums:
            out[n] = "val" if n in val_set else "train"
    else:                                     # one block: last part = validation
        n_val = round(VAL_FRAC * len(nums))
        for i, n in enumerate(nums):
            if i >= len(nums) - n_val:
                out[n] = "val"
            elif i >= len(nums) - n_val - BUFFER:
                out[n] = "buffer"
            else:
                out[n] = "train"
    return out

# 1. Collect files, remove exact copies, assign splits
paths, labels, nums, split, all_hashes = [], [], [], [], []
n_removed = 0
for label, c in enumerate(classes):
    files = sorted(p for p in (RAW / c).iterdir() if p.suffix.lower() in EXT)
    originals = [p for p in files if "copy" not in p.stem.lower()]
    copies = [p for p in files if "copy" in p.stem.lower()]
    hashes = [md5(p) for p in originals]
    if len(set(hashes)) != len(hashes):
        raise ValueError(f"{c}: some originals are identical to each other")
    for p in copies:
        if md5(p) not in set(hashes):
            raise ValueError(f"{c}: copy without identical original: {p.name}")
    n_removed += len(copies)
    all_hashes += hashes
    originals.sort(key=number)

    key = c.replace("_", "")                  # BTR_60 -> BTR60
    if (MIRROR / "train" / key).exists():
        train17 = mirror_numbers(MIRROR / "train" / key)
        test15 = mirror_numbers(MIRROR / "test" / key)
        if train17 & test15:
            raise ValueError(f"{c}: mirror train and test overlap")
        in17 = split_17([number(p) for p in originals if number(p) in train17])
        print(f"{c}: 17° blocks: {describe(blocks_of(list(in17)))}")
        print(f"{' ' * len(c)}  15° blocks: "
              f"{describe(blocks_of([number(p) for p in originals if number(p) in test15]))}")
        for p in originals:
            n = number(p)
            s = "test" if n in test15 else in17.get(n, "extra")
            paths.append(p); labels.append(label); nums.append(n); split.append(s)
    else:   # SLICY: assigned by number ranges of the other classes (ASSUMPTION)
        print(f"{c}: not in mirror -> assigned by number range (assumption)")
        in17 = split_17([number(p) for p in originals if 19377 <= number(p) <= 20013])
        for p in originals:
            n = number(p)
            if 14931 <= n <= 15267:
                s = "test"
            else:
                s = in17.get(n, "extra")
            paths.append(p); labels.append(label); nums.append(n); split.append(s)
labels, nums, split = np.array(labels), np.array(nums), np.array(split)

# 2. Checks BEFORE loading images
print("\ncopies removed:", n_removed, "| unique images:", len(paths))  # expect 2047 and 7419
if len(set(all_hashes)) != len(all_hashes):
    raise ValueError("Identical images found in more than one place")

names = ["train", "val", "buffer", "test", "extra", "unassigned"]
print("\nImages per class and split:")
print(f"{'class':10s}" + "".join(f"{n:>12s}" for n in names))
for label, c in enumerate(classes):
    row = [int(((labels == label) & (split == n)).sum()) for n in names]
    print(f"{c:10s}" + "".join(f"{v:>12d}" for v in row))
    if c.replace("_", "") in {d.name for d in (MIRROR / "train").iterdir()}:
        if min(row[:2] + [row[3]]) == 0:
            raise ValueError(f"{c}: train, val or test is empty")

# 3. Load, resize, save
def load(p):
    im = Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im)

X = np.stack([load(p) for p in paths]).astype("uint8")
Path("data/processed").mkdir(parents=True, exist_ok=True)
np.savez_compressed("data/processed/mstar_kaggle.npz", X=X, y=labels, split=split,
                    numbers=nums, classes=np.array(classes),
                    names=np.array([f"{p.parent.name}/{p.name}" for p in paths]))
print("\nsaved | X shape:", X.shape)