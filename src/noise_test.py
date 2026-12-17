
"""Article-style noise test for the AFRL A-ConvNet.

Run from the repository root after preparing the AFRL data and training/saving
models/aconvnet_afrl.keras:
    python src/noise_test_afrl.py

For each test image, this script randomly selects 1%, 5%, 10%, or 15% of its
pixels and replaces them with values drawn from a uniform distribution.
This follows the noise procedure described by Chen et al. (2016). The article
does not state the uniform interval's endpoints, so the interval is a choice:

  --range image   (default) each image's own [min, max]: the noise has the same
                  brightness range as the image it is put in, as in Chen's Fig. 4.
  --range global  the [min, max] of ALL training pixels (0 to 16.8). Almost every
                  noise pixel is then far brighter than any normal pixel (99% of
                  training pixels are below 0.44), so this is a much harsher test.

Pass --uniform-min and --uniform-max to set a fixed interval explicitly.

Noise is applied to raw AFRL magnitude values after the 88x88 centre crop and
before the training-set normalisation. The model is not retrained.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


CROP = 88
NOISE_PERCENTAGES = [1, 5, 10, 15]
DEFAULT_REPS = 5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/mstar_afrl.npz",
                        help="processed AFRL data created by prepare_afrl.py")
    parser.add_argument("--model", default="models/aconvnet_afrl.keras",
                        help="Keras model saved by model_new.py")
    parser.add_argument("--out", default="results/aconvnet_afrl_noise.json",
                        help="output JSON file")
    parser.add_argument("--crop", type=int, default=CROP,
                        help="centre-crop size; must match the trained model")
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS,
                        help="independent noise draws per level; use 1 for one draw")
    parser.add_argument("--seed", type=int, default=1234,
                        help="random seed for reproducible corruption draws")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="inference batch size")
    parser.add_argument("--range", choices=["image", "global"], default="image",
                        help="interval of the uniform noise (see above)")
    parser.add_argument("--uniform-min", type=float, default=None,
                        help="fixed lower bound for replacement values; defaults to train-set minimum")
    parser.add_argument("--uniform-max", type=float, default=None,
                        help="fixed upper bound for replacement values; defaults to train-set maximum")
    return parser.parse_args()


def centre_crop(images, size):
    """Centre-crop a stack of images with shape (N, H, W)."""
    if images.ndim != 3:
        raise ValueError(f"Expected image array with shape (N,H,W); got {images.shape}")
    height, width = images.shape[1:]
    if height < size or width < size:
        raise ValueError(f"Cannot crop {height}x{width} images to {size}x{size}")
    top = (height - size) // 2
    left = (width - size) // 2
    return images[:, top:top + size, left:left + size]


def replace_random_pixels(images, percent, rng, uniform_min, uniform_max):
    """Replace exactly the requested pixel proportion in each image.

    Pixel positions are sampled uniformly without replacement. Replacement
    values are independent uniform draws from [uniform_min, uniform_max).
    uniform_min/uniform_max are numbers, or arrays with one value per image.
    """
    n_images, height, width = images.shape
    n_pixels = height * width
    n_replace = int(np.floor(n_pixels * percent / 100.0 + 0.5))
    if n_replace == 0:
        return images.copy()

    flat = images.reshape(n_images, n_pixels).copy()
    # Random scores give each pixel an equal chance of being selected. Taking
    # the n_replace smallest scores selects exactly that many distinct pixels.
    scores = rng.random((n_images, n_pixels))
    selected = np.argpartition(scores, kth=n_replace - 1, axis=1)[:, :n_replace]
    low = np.broadcast_to(np.asarray(uniform_min, np.float32).reshape(-1, 1), (n_images, 1))
    high = np.broadcast_to(np.asarray(uniform_max, np.float32).reshape(-1, 1), (n_images, 1))
    replacement_values = (low + rng.random((n_images, n_replace)) * (high - low)).astype(np.float32)
    rows = np.arange(n_images)[:, None]
    flat[rows, selected] = replacement_values
    return flat.reshape(n_images, height, width)


def main():
    args = parse_args()
    if args.reps < 1:
        raise SystemExit("--reps must be at least 1")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    if (args.uniform_min is None) != (args.uniform_max is None):
        raise SystemExit("Set both --uniform-min and --uniform-max, or neither.")
    if (args.uniform_min is not None and
            args.uniform_min >= args.uniform_max):
        raise SystemExit("--uniform-min must be less than --uniform-max.")

    data_path = Path(args.data)
    model_path = Path(args.model)
    if not data_path.exists():
        raise SystemExit(f"Data file not found: {data_path}. Run src/prepare_afrl.py first.")
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}. Run src/model_new.py first.")

    with np.load(data_path, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"].astype(np.int64)
        split = data["split"].astype(str)
        classes = [str(c) for c in data["classes"].tolist()]
        depression = data["depression"] if "depression" in data.files else None

    train_mask = split == "train"
    test_mask = split == "test"
    if not np.any(train_mask):
        raise SystemExit("No training images found in the NPZ file.")
    if not np.any(test_mask):
        raise SystemExit("No test images found in the NPZ file.")
    if depression is not None and not np.all(np.asarray(depression)[test_mask] == 15):
        raise SystemExit("Expected all test images to have 15-degree depression.")

    # Match model_new.py: calculate normalization statistics from the original
    # 17-degree training images, before centre cropping.
    x_train = X[train_mask].astype(np.float32, copy=False)
    mean = float(x_train.mean())
    std = float(x_train.std())
    if not np.isfinite(std) or std == 0:
        raise SystemExit(f"Invalid training standard deviation: {std}")

    # The article describes uniform replacement noise but does not report its
    # range. Use the training-set raw magnitude range unless explicitly set.
    if args.uniform_min is None and args.range == "global":
        uniform_min = float(x_train.min())
        uniform_max = float(x_train.max())
        uniform_range_source = "global min/max of raw training images"
    elif args.uniform_min is None:
        uniform_min = uniform_max = None      # set per image below, after cropping
        uniform_range_source = "per-image min/max (of the 88x88 crop)"
    else:
        uniform_min = float(args.uniform_min)
        uniform_max = float(args.uniform_max)
        uniform_range_source = "command-line values"

    x_raw = X[test_mask].astype(np.float32, copy=True)
    y_true = y[test_mask]
    x_raw = centre_crop(x_raw, args.crop)
    if uniform_min is None:
        uniform_min = x_raw.min(axis=(1, 2))
        uniform_max = x_raw.max(axis=(1, 2))

    model = tf.keras.models.load_model(model_path, compile=False)
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if input_shape[1] not in (None, args.crop) or input_shape[2] not in (None, args.crop):
        raise SystemExit(
            f"Model input shape {input_shape} does not match --crop {args.crop}. "
            "Use the crop size used during training."
        )
    if input_shape[-1] not in (None, 1):
        raise SystemExit(f"Expected a single-channel model input; got {input_shape}")
    if model.output_shape[-1] != len(classes):
        raise SystemExit(
            f"Model has {model.output_shape[-1]} outputs but the AFRL NPZ has "
            f"{len(classes)} classes. Check that the model and data match."
        )
    if y_true.min() < 0 or y_true.max() >= len(classes):
        raise SystemExit("Test labels do not match the class indices in the NPZ file.")

    rng = np.random.default_rng(args.seed)
    accelerator = bool(tf.config.list_logical_devices("GPU"))
    device_info = "TensorFlow GPU" if accelerator else "CPU"
    print(
        f"model: {model_path} | data: {data_path} | device: {device_info} | "
        f"classes: {len(classes)} | test images: {len(y_true)}"
    )
    print(f"normalization mean={mean:.6g}, std={std:.6g}")
    if np.ndim(uniform_min) == 0:
        print(f"uniform replacement interval: [{uniform_min:.6g}, {uniform_max:.6g}) "
              f"({uniform_range_source})")
    else:
        print(f"uniform replacement interval: {uniform_range_source}; median image max "
              f"{float(np.median(uniform_max)):.3g}")

    def accuracy(raw_images):
        # Apply the same train-derived standardisation used by model_new.py.
        x = ((raw_images - mean) / std)[..., np.newaxis].astype(np.float32)
        logits = model.predict(x, batch_size=args.batch_size, verbose=0)
        predictions = np.argmax(logits, axis=1)
        return float(np.mean(predictions == y_true))

    clean_acc = accuracy(x_raw)
    print(f"clean test accuracy: {clean_acc:.4f}")

    noise_results = {}
    for percent in NOISE_PERCENTAGES:
        scores = []
        for _ in range(args.reps):
            x_corrupt = replace_random_pixels(
                x_raw, percent, rng, uniform_min, uniform_max
            )
            scores.append(accuracy(x_corrupt))
        mean_acc = float(np.mean(scores))
        std_acc = float(np.std(scores))
        noise_results[str(percent)] = {"mean": mean_acc, "std": std_acc}
        print(
            f"  {percent:>2}% pixels replaced | accuracy "
            f"{mean_acc:.4f} +/- {std_acc:.4f}"
        )

    result = {
        "dataset": "AFRL MSTAR SOC, 10 classes",
        "model": str(model_path),
        "data": str(data_path),
        "classes": classes,
        "n_test": int(len(y_true)),
        "crop": int(args.crop),
        "normalization": {"mean": mean, "std": std},
        "noise_type": "random pixel replacement with uniform values",
        "noise_percentages": noise_results,
        "uniform_value_interval": ([uniform_min, uniform_max] if np.ndim(uniform_min) == 0
                                   else "per image: [min, max] of its 88x88 crop"),
        "uniform_interval_source": uniform_range_source,
        "reps": int(args.reps),
        "seed": int(args.seed),
        "clean_acc": clean_acc,
        "noise_applied_to": "raw AFRL magnitude after centre crop, before normalization",
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()