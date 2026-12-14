"""Noise robustness test for the AFRL MSTAR A-ConvNet.

Run from the project root after preparing the AFRL data and training the model:
    python src/noise_test.py

Defaults:
    data/processed/mstar_afrl.npz
    models/aconvnet_afrl.keras
    results/aconvnet_afrl_noise.json

The test uses the held-out 15-degree test split. It center-crops each image to
88 x 88, replaces a specified percentage of pixels with random intensities,
then applies the same training-set mean and standard deviation used by
src/model_new.py. By default, replacement intensities are sampled from the
empirical distribution of training pixels. Use --replacement uniform if your
specified protocol calls for uniform random values between the training-set
minimum and maximum.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras

CROP_SIZE = 88
NOISE_LEVELS = [i / 100 for i in range(1, 16)]


def text_array(values):
    """Convert an array of strings or byte strings to ordinary Python strings."""
    values = np.asarray(values)
    if values.dtype.kind == "S":
        values = np.char.decode(values, "utf-8")
    return values.astype(str)


def main():
    parser = argparse.ArgumentParser(
        description="Run pixel-replacement noise tests on the AFRL MSTAR test split."
    )
    parser.add_argument(
        "--data", default="data/processed/mstar_afrl.npz",
        help="Prepared AFRL .npz file (default: %(default)s)",
    )
    parser.add_argument(
        "--model", default="models/aconvnet_afrl.keras",
        help="Trained Keras AFRL model (default: %(default)s)",
    )
    parser.add_argument(
        "--output", default="results/aconvnet_afrl_noise.json",
        help="Where to save the results (default: %(default)s)",
    )
    parser.add_argument("--reps", type=int, default=5,
                        help="Independent noise draws per noise level (default: 5)")
    parser.add_argument("--seed", type=int, default=1234,
                        help="Random seed for reproducible noise draws (default: 1234)")
    parser.add_argument("--batch-size", type=int, default=500,
                        help="Prediction batch size (default: 500)")
    parser.add_argument(
        "--replacement", choices=["train_empirical", "uniform"],
        default="train_empirical",
        help="Distribution for replacement intensities (default: train_empirical)",
    )
    args = parser.parse_args()

    if args.reps < 1:
        parser.error("--reps must be at least 1")

    rng = np.random.default_rng(args.seed)

    # Load prepared AFRL data.
    with np.load(args.data) as data:
        X = data["X"]
        y = np.asarray(data["y"]).astype(np.int64)
        split = text_array(data["split"])
        classes = text_array(data["classes"])

    # The AFRL preparation script normally saves X as (N, 128, 128).
    # Also accept a singleton channel dimension, if present.
    if X.ndim == 4 and X.shape[-1] == 1:
        X = X[..., 0]
    if X.ndim != 3:
        raise ValueError(f"Expected X to have shape (N, H, W); received {X.shape}")
    if len(X) != len(y) or len(X) != len(split):
        raise ValueError("X, y, and split have different numbers of rows")

    train_mask = split == "train"
    test_mask = split == "test"
    if not train_mask.any():
        raise ValueError("No rows have split == 'train' in the AFRL data file")
    if not test_mask.any():
        raise ValueError("No rows have split == 'test' in the AFRL data file")

    height, width = X.shape[1:]
    if height < CROP_SIZE or width < CROP_SIZE:
        raise ValueError(f"Images must be at least {CROP_SIZE} x {CROP_SIZE}; got {height} x {width}")
    top = (height - CROP_SIZE) // 2
    left = (width - CROP_SIZE) // 2

    # Match src/model_new.py: calculate normalization statistics on the full
    # 128 x 128 training images, then apply them to the 88 x 88 model inputs.
    X_float = X.astype(np.float32, copy=False)
    train_images = X_float[train_mask]
    train_mean = float(train_images.mean())
    train_std = float(train_images.std())
    if not np.isfinite(train_std) or train_std == 0:
        raise ValueError(f"Invalid training standard deviation: {train_std}")

    X_test = X_float[test_mask, top:top + CROP_SIZE, left:left + CROP_SIZE].copy()
    y_test = y[test_mask]
    n_test = len(y_test)
    n_pixels = CROP_SIZE * CROP_SIZE

    if np.any(y_test < 0) or np.any(y_test >= len(classes)):
        raise ValueError("Test labels fall outside the class indices in the data file")

    # Replacement values are generated from the training data only. For the
    # empirical option, sample from training-image center crops, which have the
    # same size/scale as the test inputs seen by the model.
    train_crops = train_images[:, top:top + CROP_SIZE, left:left + CROP_SIZE]
    train_pixel_min = float(train_crops.min())
    train_pixel_max = float(train_crops.max())
    if args.replacement == "train_empirical":
        train_pixels = train_crops.reshape(-1)
        pool_size = min(250_000, train_pixels.size)
        replacement_pool = rng.choice(train_pixels, size=pool_size, replace=False)
    else:
        replacement_pool = None

    # Load the saved AFRL model. It should have one output per saved class.
    model = keras.models.load_model(args.model, compile=False)
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        raise ValueError("This script expects a single-output classification model")
    if output_shape[-1] != len(classes):
        raise ValueError(
            f"Model has {output_shape[-1]} outputs but the data file lists "
            f"{len(classes)} classes: {classes.tolist()}"
        )

    print(f"Model: {args.model}")
    print(f"Data: {args.data}")
    print(f"Classes ({len(classes)}): {', '.join(classes)}")
    print(f"Train / test images: {int(train_mask.sum())} / {n_test}")
    print(f"Training normalization: mean={train_mean:.6g}, std={train_std:.6g}")
    print(f"Replacement method: {args.replacement}")

    def predict(x_raw):
        # Match the AFRL training pipeline: standardize raw magnitudes and add
        # the single grayscale channel expected by the Keras model.
        x = ((x_raw - train_mean) / train_std).astype(np.float32)[..., None]
        scores = model.predict(x, batch_size=args.batch_size, verbose=0)
        return np.asarray(scores).argmax(axis=1)

    def accuracy_by_class(pred):
        values = {}
        for class_id, class_name in enumerate(classes):
            mask = y_test == class_id
            values[class_name] = (
                float(np.mean(pred[mask] == y_test[mask])) if mask.any() else None
            )
        return values

    # Clean baseline.
    clean_pred = predict(X_test)
    clean_acc = float(np.mean(clean_pred == y_test))
    print(f"Clean test accuracy: {clean_acc:.4f}")

    results = {
        "dataset": "AFRL MSTAR",
        "model": args.model,
        "data": args.data,
        "test_split": "prepared AFRL test split (15-degree depression angle)",
        "classes": classes.tolist(),
        "n_test": int(n_test),
        "crop_size": CROP_SIZE,
        "normalization": {"mean": train_mean, "std": train_std},
        "replacement_method": args.replacement,
        "replacement_value_range_from_training_crops": [train_pixel_min, train_pixel_max],
        "clean_accuracy": clean_acc,
        "clean_per_class_accuracy": accuracy_by_class(clean_pred),
        "repetitions_per_level": args.reps,
        "seed": args.seed,
        "pixel_replacement": {},
    }

    for fraction in NOISE_LEVELS:
        repeat_acc = []
        repeat_class_acc = {name: [] for name in classes}
        n_replace = max(1, int(round(fraction * n_pixels)))

        for _ in range(args.reps):
            # Start every run from the same clean test images; noise is never
            # accumulated across rates or repetitions.
            corrupted = X_test.copy()
            flat = corrupted.reshape(n_test, n_pixels)
            for image_i in range(n_test):
                positions = rng.choice(n_pixels, size=n_replace, replace=False)
                if args.replacement == "train_empirical":
                    replacement_values = rng.choice(
                        replacement_pool, size=n_replace, replace=True
                    )
                else:
                    replacement_values = rng.uniform(
                        train_pixel_min, train_pixel_max, size=n_replace
                    )
                flat[image_i, positions] = replacement_values

            pred = predict(corrupted)
            repeat_acc.append(float(np.mean(pred == y_test)))
            per_class = accuracy_by_class(pred)
            for class_name, value in per_class.items():
                if value is not None:
                    repeat_class_acc[class_name].append(value)

        level_key = f"{fraction:.2f}"
        level_result = {
            "fraction_replaced": fraction,
            "pixels_replaced_per_image": n_replace,
            "accuracy_mean": float(np.mean(repeat_acc)),
            "accuracy_sd": float(np.std(repeat_acc)),
            "accuracy_each_rep": repeat_acc,
            "per_class_accuracy_mean": {
                name: (float(np.mean(values)) if values else None)
                for name, values in repeat_class_acc.items()
            },
        }
        results["pixel_replacement"][level_key] = level_result
        print(
            f"{fraction:>5.0%} replaced | accuracy "
            f"{level_result['accuracy_mean']:.4f} "
            f"+/- {level_result['accuracy_sd']:.4f}"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()