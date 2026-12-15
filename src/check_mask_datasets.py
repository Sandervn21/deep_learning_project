"""Validate metadata alignment and mask outputs for make_masks.py.

Expected files, alongside the original NPZ:
  mstar_afrl.npz
  mstar_afrl_bg.npz
  mstar_afrl_veh.npz
  mstar_afrl_ctrl.npz
  mstar_afrl_masks.npz

Run from the repository root:
  python src/check_mask_datasets.py

Or point to a differently located/or-named original file:
  python src/check_mask_datasets.py --original data/processed/mstar_afrl.npz

The script checks that each masked dataset has the same labels, splits, names,
IDs, and AFRL metadata as the original, while its X images have actually been
changed. It also checks the saved mask/control arrays, fallback flags, and donor
indices. It does not assess whether the masks are semantically correct; continue
to inspect results/mask_examples.png and the flagged fallback cases.
"""
import argparse
from pathlib import Path

import numpy as np


REQUIRED_IMAGE_META = {
    "y", "split", "numbers", "classes", "names",
    "azimuth", "depression", "serial",
}
VARIANTS = ["bg", "veh", "ctrl"]


def fail(message, errors):
    print(f"FAIL: {message}")
    errors.append(message)


def pass_msg(message):
    print(f"PASS: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", default="data/processed/mstar_afrl.npz",
                        help="original AFRL NPZ used as input to make_masks.py")
    args = parser.parse_args()

    original_path = Path(args.original)
    if not original_path.exists():
        raise SystemExit(f"Original dataset not found: {original_path}")

    output_dir = original_path.parent
    stem = original_path.stem
    errors = []

    with np.load(original_path, allow_pickle=False) as original:
        original_keys = set(original.files)
        missing = REQUIRED_IMAGE_META.difference(original_keys)
        if "X" not in original_keys or missing:
            raise SystemExit(
                f"Original NPZ is missing keys: {sorted(missing | ({'X'} - original_keys))}"
            )
        X_original = original["X"]
        original_meta = {key: original[key] for key in original.files if key != "X"}

    n = len(X_original)
    print(f"Original: {original_path}")
    print(f"X shape/dtype: {X_original.shape} / {X_original.dtype}")
    print(f"Rows: {n}")

    if X_original.ndim != 3 or X_original.shape[1:] != (128, 128):
        fail(f"Expected X shape (N, 128, 128), got {X_original.shape}", errors)
    else:
        pass_msg("original image array has expected (N, 128, 128) shape")

    bad_lengths = [key for key in ("y", "split", "numbers", "names", "azimuth",
                                    "depression", "serial")
                   if len(original_meta[key]) != n]
    if bad_lengths:
        fail(f"per-image metadata length differs from N for: {bad_lengths}", errors)
    else:
        pass_msg("all per-image metadata arrays have the same length as X")

    labels = original_meta["y"].astype(int)
    splits = original_meta["split"].astype(str)
    names = original_meta["names"].astype(str)
    classes = [str(c) for c in original_meta["classes"].tolist()]
    print("Images per split:", {s: int(np.sum(splits == s))
                                  for s in ("train", "val", "test")})
    print("Class labels:", classes)
    if len(names) != len(set(names.tolist())):
        fail("original names contain duplicates", errors)
    else:
        pass_msg("original names are unique")

    # Compare each masked NPZ with the original. The mask generator should
    # preserve every metadata key exactly and modify image pixels only.
    for tag in VARIANTS:
        path = output_dir / f"{stem}_{tag}.npz"
        if not path.exists():
            fail(f"missing variant file: {path}", errors)
            continue

        with np.load(path, allow_pickle=False) as variant:
            keys = set(variant.files)
            if keys != original_keys:
                fail(
                    f"{path.name} keys differ; missing={sorted(original_keys - keys)}, "
                    f"extra={sorted(keys - original_keys)}",
                    errors,
                )
            if "X" not in keys:
                continue

            X_variant = variant["X"]
            if X_variant.shape != X_original.shape:
                fail(f"{path.name} X shape {X_variant.shape} != {X_original.shape}", errors)
                continue
            if X_variant.dtype != X_original.dtype:
                print(f"WARNING: {path.name} X dtype {X_variant.dtype} differs from "
                      f"original dtype {X_original.dtype}")

            metadata_mismatches = []
            for key in original_keys - {"X"}:
                if key not in keys or not np.array_equal(original_meta[key], variant[key]):
                    metadata_mismatches.append(key)
            if metadata_mismatches:
                fail(f"{path.name} metadata changed: {sorted(metadata_mismatches)}", errors)
            else:
                pass_msg(f"{path.name}: labels, split, names, IDs, and other metadata match")

            # Compare in batches to avoid allocating one full-size boolean array.
            changed_pixels = 0
            changed_images = 0
            batch_size = 128
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                different = X_variant[start:stop] != X_original[start:stop]
                changed_pixels += int(different.sum())
                changed_images += int(different.reshape(stop - start, -1).any(axis=1).sum())

            changed_fraction = changed_pixels / X_original.size
            print(
                f"{path.name}: changed images {changed_images}/{n}; "
                f"changed pixels {changed_pixels:,} ({changed_fraction:.2%} of all pixels)"
            )
            if changed_pixels == 0:
                fail(f"{path.name} is pixel-identical to the original", errors)
            else:
                pass_msg(f"{path.name} contains modified image pixels")

    # Validate the separate masks/control archive written by make_masks.py.
    masks_path = output_dir / f"{stem}_masks.npz"
    if not masks_path.exists():
        fail(f"missing masks archive: {masks_path}", errors)
    else:
        with np.load(masks_path, allow_pickle=False) as archive:
            required_masks = {"mask", "control", "fallback", "donor", "names"}
            missing_masks = required_masks.difference(archive.files)
            if missing_masks:
                fail(f"{masks_path.name} missing keys: {sorted(missing_masks)}", errors)
            else:
                masks = archive["mask"]
                control = archive["control"]
                fallback = archive["fallback"].astype(bool)
                donor = archive["donor"].astype(int)
                mask_names = archive["names"].astype(str)

                expected_shape = (n, 128, 128)
                if masks.shape != expected_shape or control.shape != expected_shape:
                    fail(
                        f"mask/control shapes should both be {expected_shape}; "
                        f"got {masks.shape} and {control.shape}",
                        errors,
                    )
                else:
                    pass_msg("mask and control arrays have shape (N, 128, 128)")

                if len(fallback) != n or len(donor) != n or len(mask_names) != n:
                    fail("fallback, donor, or mask-name array has the wrong length", errors)

                if not np.array_equal(mask_names, names):
                    fail("names in masks archive do not match original row order", errors)
                else:
                    pass_msg("mask archive names match original row order")

                if n and (np.any(donor < 0) or np.any(donor >= n)):
                    fail("donor indices contain values outside [0, N)", errors)
                elif n and np.any(donor == np.arange(n)):
                    fail("some vehicle-only images use themselves as donor", errors)
                else:
                    pass_msg("all donor indices are valid and point to another image")

                if masks.shape == expected_shape and control.shape == expected_shape:
                    mask_area = masks.sum(axis=(1, 2)).astype(float)
                    control_area = control.sum(axis=(1, 2)).astype(float)
                    ratio = control_area / np.maximum(mask_area, 1)
                    overlap = int(np.logical_and(masks, control).sum())
                    print(
                        f"mask area: median {np.median(mask_area):.0f} pixels; "
                        f"fallback boxes: {int(fallback.sum())}/{n}"
                    )
                    print(
                        f"control/mask area ratio: median {np.median(ratio):.2f}; "
                        f"below 0.90: {int((ratio < 0.90).sum())}/{n}; "
                        f"above 1.10: {int((ratio > 1.10).sum())}/{n}"
                    )
                    print(f"mask/control overlap: {overlap} pixels")
                    if overlap:
                        fail("control regions overlap the target/shadow masks", errors)
                    else:
                        pass_msg("control regions do not overlap target/shadow masks")

                    # make_masks.py confines both masks to the centre 88x88 crop.
                    outside_any = (
                        masks[:, :20, :].any() or masks[:, 108:, :].any()
                        or masks[:, 20:108, :20].any() or masks[:, 20:108, 108:].any()
                        or control[:, :20, :].any() or control[:, 108:, :].any()
                        or control[:, 20:108, :20].any() or control[:, 20:108, 108:].any()
                    )
                    if outside_any:
                        fail("mask or control pixels occur outside the centre 88x88 crop", errors)
                    else:
                        pass_msg("mask and control pixels stay inside the centre 88x88 crop")

                    for class_id, class_name in enumerate(classes):
                        count = int(fallback[labels == class_id].sum())
                        print(f"fallbacks {class_name:7s}: {count}")

    print("\nValidation summary:")
    if errors:
        print(f"{len(errors)} problem(s) found:")
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)
    print("All structural/alignment checks passed.")
    print("This does not prove mask quality; inspect mask_examples.png and fallback cases.")


if __name__ == "__main__":
    main()
