import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

RAW = Path("data/kaggle/raw/Padded_imgs")
classes = sorted(d.name for d in RAW.iterdir() if d.is_dir())

# 1. Runs of consecutive frame numbers per class
print("Runs of consecutive frame numbers per class:")
for c in classes:
    items = []
    for p in (RAW / c).iterdir():
        m = re.match(r"([A-Za-z]+)(\d+)", p.stem)
        if m:
            items.append((m.group(1), int(m.group(2))))
    items.sort()
    runs, start, prev = [], items[0], items[0]
    for it in items[1:]:
        if it[0] != prev[0] or it[1] != prev[1] + 1:
            runs.append((start, prev))
            start = it
        prev = it
    runs.append((start, prev))
    print(f"\n{c}: {len(items)} files, {len(runs)} runs")
    for s, e in runs[:10]:
        print(f"   {s[0]}{s[1]} to {e[0]}{e[1]}  (n={e[1] - s[1] + 1})")
    if len(runs) > 10:
        print("   ...")

# 2. Image size over ALL files (only reads headers, so it is fast)
sizes = Counter(Image.open(p).size for p in RAW.rglob("*") if p.is_file())
print("\nAll image sizes:", dict(sizes))

# 3. One image per class: channels equal? corner vs centre brightness
print("\nPer-class check (first image):")
tiles = []
for c in classes:
    p = sorted((RAW / c).iterdir())[0]
    im = Image.open(p).convert("RGB")
    a = np.asarray(im).astype(float)
    same = np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])
    print(f"  {c}: R=G=B {same}, corner mean {a[:20, :20].mean():.1f}, "
          f"centre mean {a[168:200, 168:200].mean():.1f}, min {a.min():.0f}, max {a.max():.0f}")
    tiles.append(im.resize((184, 184)))

montage = Image.new("RGB", (184 * 4, 184 * 2))
for i, t in enumerate(tiles):
    montage.paste(t, ((i % 4) * 184, (i // 4) * 184))
montage.save("data/kaggle/montage.png")
print("\nSaved data/kaggle/montage.png")
