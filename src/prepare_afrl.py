"""Prepare the original AFRL MSTAR data (SOC, 10 classes) for training.

Input : the unzipped AFRL downloads in data/afrl/
          - MSTAR Target Chips (T72 BMP2 BTR70 SLICY), CD 1
          - MSTAR / IU Mixed Targets, CD 1 and CD 2
Output: data/processed/mstar_afrl.npz with the same keys as prepare_data.py
        (X, y, split, numbers, classes, names) plus azimuth, depression, serial.

Run from the project folder:
    python src/prepare_afrl.py
or point it at other folders (e.g. the unzipped CDs in Downloads):
    python src/prepare_afrl.py --raw ~/Downloads/MSTAR_PUBLIC_TARGETS_CHIPS_T72_BMP2_BTR70_SLICY \
        ~/Downloads/MSTAR_PUBLIC_MIXED_TARGETS_CD1 ~/Downloads/MSTAR_PUBLIC_MIXED_TARGETS_CD2

The standard SOC set-up (Chen et al. 2016, Table I): one serial number per
vehicle type, train = 17 degrees depression, test = 15 degrees.
"""
import argparse
import hashlib
import re
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--raw", nargs="+", default=["data/afrl"],
                help="folder(s) with the unzipped AFRL MSTAR downloads")
ap.add_argument("--out", default="data/processed/mstar_afrl.npz")
args = ap.parse_args()
RAWS = [Path(r).expanduser() for r in args.raw]
OUT = Path(args.out)
SIZE = 128            # centre crop; some chips are larger (up to ~193 px)
VAL_SECTORS = 2       # validation: 2 of 20 azimuth sectors (18 deg each) per class = ~10%
SEED = 0

# Chen et al. (2016) Table I: class -> (serial number, # train @17, # test @15)
# One exception: Table I lists 196 BMP2 test images, but the AFRL files contain 195
# (checked on the real data; Peng et al. 2022, Table II, also list 195). Total test = 2,425.
SOC = {
    "2S1":    ("b01",       299, 274),
    "BMP2":   ("9563",      233, 195),
    "BRDM2":  ("E-71",      298, 274),
    "BTR60":  ("k10yt7532", 256, 195),
    "BTR70":  ("c71",       233, 196),
    "D7":     ("92v13015",  299, 274),
    "T62":    ("A51",       299, 273),
    "T72":    ("132",       232, 196),
    "ZIL131": ("E12",       299, 274),
    "ZSU234": ("d08",       299, 274),
}
classes = sorted(SOC)


def norm(s):
    """Serial numbers are written differently in places (E-71 / E71, upper/lower case)."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


serial_to_class = {norm(s): c for c, (s, _, _) in SOC.items()}


# ---------------------------------------------------------------------------
# Reading one MSTAR file
# ---------------------------------------------------------------------------
# A file starts with a text header ("Phoenix header") that ends with the line
# [EndofPhoenixHeader]. After the header (plus an optional "native" header)
# come rows x cols magnitude values (big-endian float32), then the phase values.
# We only use the magnitude: how strongly the radar signal bounced back.
def read_header(raw):
    end = raw.find(b"[EndofPhoenixHeader]")
    if end < 0:
        return None
    hdr = {}
    for line in raw[:end].decode("ascii", errors="ignore").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            hdr[key.strip()] = value.strip()
    return hdr


def read_mstar(path):
    raw = path.read_bytes()
    hdr = read_header(raw[:4096] if len(raw) > 4096 else raw)
    if hdr is None:
        return None, None                          # not an MSTAR data file
    rows, cols = int(hdr["NumberOfRows"]), int(hdr["NumberOfColumns"])
    offset = int(hdr["PhoenixHeaderLength"]) + int(hdr.get("native_header_length", 0))
    if len(raw) < offset + 4 * rows * cols:
        raise ValueError(f"{path}: file shorter than the header says")
    mag = np.frombuffer(raw, dtype=">f4", count=rows * cols, offset=offset)
    return mag.reshape(rows, cols).astype(np.float32), hdr


def centre_crop(img, size):
    h, w = img.shape
    if h < size or w < size:
        raise ValueError(f"image {h}x{w} smaller than {size}x{size}")
    t, l = (h - size) // 2, (w - size) // 2
    return img[t:t + size, l:l + size]


# ---------------------------------------------------------------------------
# 1. Scan all files and keep the SOC ones
# ---------------------------------------------------------------------------
for RAW in RAWS:
    if not RAW.exists():
        raise SystemExit(f"{RAW} not found. Unzip the AFRL downloads there first.")

records, skipped, seen = [], {"no_header": 0, "other_serial": 0, "other_angle": 0}, {}
all_files = [(RAW, p) for RAW in RAWS for p in sorted(RAW.rglob("*")) if p.is_file()]
for RAW, path in all_files:
    if path.suffix.lower() in {".jpg", ".jpeg", ".gif", ".htm", ".html", ".txt", ".pdf"}:
        continue
    try:
        img, hdr = read_mstar(path)
    except (KeyError, ValueError) as e:
        print("could not read", path, "->", e)
        continue
    if img is None:
        skipped["no_header"] += 1
        continue
    cls = serial_to_class.get(norm(hdr.get("TargetSerNum", "")))
    if cls is None:
        skipped["other_serial"] += 1
        continue
    dep = round(float(hdr.get("DesiredDepression", hdr.get("MeasuredDepression", "nan"))))
    if dep not in (15, 17):
        skipped["other_angle"] += 1
        continue
    # the same image can sit on two CDs: keep it once
    key = hashlib.md5(img.tobytes()).hexdigest()
    if key in seen:
        print(f"duplicate image skipped: {path} (same as {seen[key]})")
        continue
    seen[key] = path
    records.append(dict(path=path, name=f"{RAW.name}/{path.relative_to(RAW)}", img=img, cls=cls, dep=dep,
                        az=float(hdr.get("TargetAz", "nan")),
                        serial=hdr.get("TargetSerNum", ""),
                        ttype=hdr.get("TargetType", "")))

print("files skipped:", skipped)
if not records:
    raise SystemExit("No SOC images found. Check the header field names (print one header).")

# ---------------------------------------------------------------------------
# 2. Check the counts against Chen et al. Table I
# ---------------------------------------------------------------------------
print(f"\n{'class':8s} {'type in header':>15s} {'17 deg':>7s} {'(paper)':>8s} {'15 deg':>7s} {'(paper)':>8s}")
ok = True
for c in classes:
    rs = [r for r in records if r["cls"] == c]
    n17, n15 = sum(r["dep"] == 17 for r in rs), sum(r["dep"] == 15 for r in rs)
    _, want17, want15 = SOC[c]
    types = ",".join(sorted({r["ttype"] for r in rs})) or "-"
    flag = "" if (n17, n15) == (want17, want15) else "   <-- differs"
    ok &= not flag
    print(f"{c:8s} {types:>15s} {n17:7d} {want17:8d} {n15:7d} {want15:8d}{flag}")
print("all counts match Table I" if ok else
      "\nSome counts differ from Table I: check before training (missing CD? other serials?).")

# ---------------------------------------------------------------------------
# 3. Split: 15 deg = test; 17 deg = train, with a validation part
# ---------------------------------------------------------------------------
# Images taken from almost the same angle look nearly identical. A random
# validation set would therefore contain near-copies of training images and
# look too good. Instead we hold out whole azimuth sectors (18 deg wide),
# chosen at random per class, as validation.
rng = np.random.default_rng(SEED)
for c in classes:
    val_sectors = set(rng.choice(20, VAL_SECTORS, replace=False).tolist())
    for r in records:
        if r["cls"] != c:
            continue
        if r["dep"] == 15:
            r["split"] = "test"
        elif int(r["az"] // 18) % 20 in val_sectors:
            r["split"] = "val"
        else:
            r["split"] = "train"

# ---------------------------------------------------------------------------
# 4. Crop, stack and save (same keys as prepare_data.py)
# ---------------------------------------------------------------------------
records.sort(key=lambda r: (r["cls"], r["dep"], r["az"]))
X = np.stack([centre_crop(r["img"], SIZE) for r in records]).astype(np.float32)
y = np.array([classes.index(r["cls"]) for r in records])
split = np.array([r["split"] for r in records])
numbers = np.arange(len(records))                # unique id per image
names = np.array([r["name"] for r in records])

OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT, X=X, y=y, split=split, numbers=numbers,
                    classes=np.array(classes), names=names,
                    azimuth=np.array([r["az"] for r in records]),
                    depression=np.array([r["dep"] for r in records]),
                    serial=np.array([r["serial"] for r in records]))

print(f"\nImages per class and split:")
print(f"{'class':8s}" + "".join(f"{s:>7s}" for s in ("train", "val", "test")))
for i, c in enumerate(classes):
    print(f"{c:8s}" + "".join(f"{int(((y == i) & (split == s)).sum()):7d}"
                              for s in ("train", "val", "test")))
print(f"\nX: {X.shape} {X.dtype} | values {X.min():.4f} to {X.max():.4f} "
      f"(raw radar magnitude, NOT 0-255)")
print("saved", OUT)
