"""Leakage/split checks for data/processed/mstar_afrl.npz.

Run from the repository root:
    python src/check_leakage_afrl.py
or specify a different processed file:
    python src/check_leakage_afrl.py --data path/to/mstar_afrl.npz

Note: in this AFRL SOC dataset, the same target serial number is intentionally
used across train/validation/test; train/validation are 17-degree images and
test images are 15-degree images. Therefore, shared (class, serial) pairs are
not treated as leakage. The script checks that this expected setup is present.
"""
import argparse
import hashlib
import re
from pathlib import Path

import numpy as np


SPLITS = ["train", "val", "test"]


def normalize_serial(value):
    """Ignore punctuation/case when comparing serial-number metadata."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def image_hashes(images):
    """MD5 hashes of each stored image array, for exact-duplicate screening."""
    return [hashlib.md5(image.tobytes()).hexdigest() for image in images]


def prep_for_correlation(images):
    """Downsample 128x128 images to 32x32, then zero-centre/unit-normalise."""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 3:
        raise ValueError(f"Expected (N,H,W) image stack; got {images.shape}")
    n, height, width = images.shape
    if height != 128 or width != 128:
        raise ValueError(
            f"Expected 128x128 AFRL chips; got {height}x{width}. "
            "Adjust prep_for_correlation if your preprocessing uses another size."
        )
    x = images.reshape(n, 32, 4, 32, 4).mean(axis=(2, 4)).reshape(n, -1)
    x -= x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norms + 1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/mstar_afrl.npz",
                        help="processed AFRL NPZ produced by prepare_afrl.py")
    args = parser.parse_args()

    path = Path(args.data)
    if not path.exists():
        raise SystemExit(f"Data file not found: {path}. Run src/prepare_afrl.py first.")

    with np.load(path, allow_pickle=False) as d:
        required = {"X", "y", "split", "numbers", "classes", "names",
                    "azimuth", "depression", "serial"}
        missing = required.difference(d.files)
        if missing:
            raise SystemExit(f"NPZ is missing required keys: {sorted(missing)}")
        X = d["X"]
        y = d["y"].astype(int)
        split = d["split"].astype(str)
        numbers = d["numbers"]
        names = d["names"].astype(str)
        classes = [str(c) for c in d["classes"].tolist()]
        azimuth = d["azimuth"]
        depression = d["depression"]
        serial = d["serial"].astype(str)

    if not (len(X) == len(y) == len(split) == len(numbers) == len(names)
            == len(azimuth) == len(depression) == len(serial)):
        raise SystemExit("NPZ arrays have inconsistent lengths.")

    print(f"File: {path}")
    print(f"X shape/dtype: {X.shape} / {X.dtype}")
    print(f"Classes: {classes}")
    print("Images per split:")
    for s in SPLITS:
        print(f"  {s}: {(split == s).sum()}")
    unknown_splits = sorted(set(split) - set(SPLITS))
    if unknown_splits:
        print("WARNING: unexpected split labels:", unknown_splits)

    # 1) Names/IDs should be unique in the prepared file and should not occur
    # in more than one split.
    print("\n--- Names and IDs ---")
    print("duplicate file names overall:", len(names) - len(set(names.tolist())))
    print("duplicate numeric IDs overall:", len(numbers) - len(set(numbers.tolist())))
    name_sets = {s: set(names[split == s].tolist()) for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            print(f"{a}&{b} shared file names:", len(name_sets[a] & name_sets[b]))

    # 2) Check the intended AFRL SOC split metadata. Serial overlap itself is
    # expected because SOC uses the same target serial in each split.
    print("\n--- Expected AFRL SOC metadata ---")
    print("depression angles by split:")
    for s in SPLITS:
        vals = sorted(set(np.asarray(depression)[split == s].astype(int).tolist()))
        expected = [15] if s == "test" else [17]
        print(f"  {s}: {vals} (expected {expected})")
        if vals != expected:
            print(f"    WARNING: {s} depression angles differ from the expected SOC setup")

    print("serial numbers by class and split (overlap is intentional in SOC):")
    for class_id, class_name in enumerate(classes):
        class_mask = y == class_id
        serial_parts = []
        normalized_all = set()
        for s in SPLITS:
            vals = sorted({normalize_serial(v) for v in serial[class_mask & (split == s)]})
            normalized_all.update(vals)
            serial_parts.append(f"{s}={vals}")
        print(f"  {class_name}: " + "; ".join(serial_parts))
        if len(normalized_all) > 1:
            print("    WARNING: more than one normalized serial number for this class")

    # 3) Exact duplicate-image checks using stored 128x128 float arrays.
    print("\n--- Exact pixel-array duplicates ---")
    hashes_by_split = {}
    for s in SPLITS:
        hs = image_hashes(X[split == s])
        hashes_by_split[s] = set(hs)
        print(f"{s} duplicate image arrays within split:", len(hs) - len(set(hs)))
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            print(f"{a}&{b} identical images:", len(hashes_by_split[a] & hashes_by_split[b]))

    # 4) Heuristic near-duplicate screen: compare each validation/test chip to
    # its most correlated training chip after block-mean downsampling.
    print("\n--- Near-duplicate correlation screen ---")
    train_mask = split == "train"
    if not np.any(train_mask):
        print("No training images; cannot calculate correlations.")
        return
    tr = prep_for_correlation(X[train_mask])
    for s in ["val", "test"]:
        query_mask = split == s
        if not np.any(query_mask):
            print(f"{s}: no images")
            continue
        q = prep_for_correlation(X[query_mask])
        best = (q @ tr.T).max(axis=1)
        print(
            f"{s}: maximum correlation with a train image | "
            f"median {np.median(best):.3f} | "
            f"95th pct {np.percentile(best, 95):.3f} | "
            f"max {best.max():.4f} | >0.999: {(best > 0.999).sum()}"
        )

    print("\nInterpretation: shared class/serial pairs are expected for this SOC split.")
    print("Exact cross-split image matches are stronger evidence of leakage.")
    print("High correlation is only a screening flag: similar target/aspect images")
    print("can be legitimate, especially across the 17-degree and 15-degree sets.")


if __name__ == "__main__":
    main()