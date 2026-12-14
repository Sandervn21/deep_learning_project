Open Artifact
Run Python




"""Evaluate one trained A-ConvNet on original and masked AFRL test images.

Run from the repository root after make_masks.py has created the datasets and
model_new.py has saved models/aconvnet_afrl.keras:
    python src/evaluate_mask_conditions.py

The same trained model is evaluated on the same 15-degree test records in four
conditions: original, background-only, vehicle-plus-shadow-only, and control.
The model is never retrained. Normalisation is computed from the ORIGINAL
training split, matching model_new.py, and is reused for all conditions.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


CROP = 88
CROP_START = (128 - CROP) // 2
BATCH_SIZE = 128
CONDITIONS = {
    "original": "original",
    "background_only": "bg",
    "vehicle_plus_shadow_only": "veh",
    "control": "ctrl",
}
METADATA_KEYS = (
    "y", "split", "numbers", "classes", "names",
    "azimuth", "depression", "serial",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", default="data/processed/mstar_afrl.npz",
                        help="original AFRL NPZ used to train the baseline")
    parser.add_argument("--model", default="models/aconvnet_afrl.keras",
                        help="trained baseline Keras model")
    parser.add_argument("--out", default="results/aconvnet_mask_conditions.json",
                        help="JSON file for metrics")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


def metrics(y_true, y_pred, n_classes):
    """Calculate accuracy, macro F1, per-class scores, and confusion matrix."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1.mean()),
        "per_class": {
            str(i): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(cm[i].sum()),
            }
            for i in range(n_classes)
        },
        "confusion_matrix": cm.tolist(),
    }


def predict_test(model, raw_test, y_test, mean, std, batch_size):
    """Centre-crop and normalise a copy of raw test images, then predict."""
    # raw_test is a fresh test-only array, so in-place normalisation is safe and
    # avoids allocating another full image tensor.
    x = raw_test[:, CROP_START:CROP_START + CROP,
                 CROP_START:CROP_START + CROP]
    x -= mean
    x /= std
    x = x[..., np.newaxis].astype(np.float32, copy=False)
    logits = model.predict(x, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(logits, axis=1).astype(np.int64)
    return metrics(y_test, y_pred, logits.shape[1])


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")

    original_path = Path(args.original)
    model_path = Path(args.model)
    if not original_path.exists():
        raise SystemExit(f"Original dataset not found: {original_path}")
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    # Load the original training statistics and the original test records.
    with np.load(original_path, allow_pickle=False) as d:
        missing = set(METADATA_KEYS + ("X",)).difference(d.files)
        if missing:
            raise SystemExit(f"Original NPZ is missing keys: {sorted(missing)}")
        X = d["X"]
        y_all = d["y"].astype(np.int64)
        split = d["split"].astype(str)
        classes = [str(c) for c in d["classes"].tolist()]
        original_meta = {key: d[key] for key in METADATA_KEYS}

        train_mask = split == "train"
        test_mask = split == "test"
        if not np.any(train_mask) or not np.any(test_mask):
            raise SystemExit("Original NPZ must contain both train and test records.")

        # This matches model_new.py: raw 128x128 training chips, before cropping.
        x_train = X[train_mask].astype(np.float32, copy=False)
        mean = float(x_train.mean())
        std = float(x_train.std())
        if not np.isfinite(std) or std == 0:
            raise SystemExit(f"Invalid original-training standard deviation: {std}")

        y_test = y_all[test_mask]
        names_test = original_meta["names"][test_mask].astype(str)
        X_original_test = X[test_mask].astype(np.float32, copy=True)

    del X, x_train
    if y_test.min() < 0 or y_test.max() >= len(classes):
        raise SystemExit("Test labels are outside the class index range.")

    model = tf.keras.models.load_model(model_path, compile=False)
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if tuple(input_shape[1:]) != (CROP, CROP, 1):
        raise SystemExit(
            f"Expected model input (None, {CROP}, {CROP}, 1), got {input_shape}"
        )
    if model.output_shape[-1] != len(classes):
        raise SystemExit(
            f"Model outputs {model.output_shape[-1]} classes; dataset has {len(classes)}"
        )

    print(f"Model: {model_path}")
    print(f"Original data: {original_path}")
    print(f"Test images: {len(y_test)} | classes: {len(classes)}")
    print(f"Using ORIGINAL train normalization: mean={mean:.7g}, std={std:.7g}")

    results = {}
    results["original"] = predict_test(
        model, X_original_test, y_test, mean, std, args.batch_size
    )
    print(
        f"original: accuracy={results['original']['accuracy']:.4f}, "
        f"macro-F1={results['original']['macro_f1']:.4f}"
    )

    output_dir = original_path.parent
    stem = original_path.stem
    for condition, suffix in list(CONDITIONS.items())[1:]:
        variant_path = output_dir / f"{stem}_{suffix}.npz"
        if not variant_path.exists():
            raise SystemExit(f"Masked dataset not found: {variant_path}")

        with np.load(variant_path, allow_pickle=False) as d:
            expected_keys = set(original_meta)
            if "X" not in d.files or not expected_keys.issubset(d.files):
                raise SystemExit(f"{variant_path.name} is missing X or metadata keys")
            mismatches = [
                key for key, base_values in original_meta.items()
                if not np.array_equal(base_values, d[key])
            ]
            if mismatches:
                raise SystemExit(
                    f"{variant_path.name} is not row-aligned with original; "
                    f"metadata differs for {mismatches}"
                )

            X_variant = d["X"]
            if X_variant.shape != (len(split), 128, 128):
                raise SystemExit(
                    f"{variant_path.name} X has unexpected shape {X_variant.shape}"
                )
            X_variant_test = X_variant[test_mask].astype(np.float32, copy=True)
            del X_variant

        results[condition] = predict_test(
            model, X_variant_test, y_test, mean, std, args.batch_size
        )
        del X_variant_test
        print(
            f"{condition}: accuracy={results[condition]['accuracy']:.4f}, "
            f"macro-F1={results[condition]['macro_f1']:.4f}"
        )

    output = {
        "model": str(model_path),
        "original_data": str(original_path),
        "test_split": "test (15-degree AFRL SOC)",
        "n_test": int(len(y_test)),
        "classes": classes,
        "normalization": {
            "source": "original training split, raw 128x128 images",
            "mean": mean,
            "std": std,
        },
        "conditions": results,
        "note": (
            "One original-trained model evaluated on identical test records. "
            "Vehicle-only condition retains the target-plus-shadow mask."
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    main()