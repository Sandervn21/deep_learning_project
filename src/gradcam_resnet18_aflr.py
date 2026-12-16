"""Grad-CAM for a trained ResNet-18 on AFRL test images.

Run from the repository root:
    python src/gradcam_resnet18_afrl.py --model models/resnet18_pre_up1_s0.keras

Saves a Grad-CAM figure and a JSON summary in results/.
"""
import argparse
import json
from pathlib import Path

import keras_hub  # Registers ResNetBackbone for loading the saved model
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras


CROP = 88
START = (128 - CROP) // 2
CONDITIONS = {
    "original": "",
    "background-only": "_bg",
    "vehicle-only": "_veh",
}
METADATA_KEYS = (
    "y", "split", "numbers", "classes", "names",
    "azimuth", "depression", "serial",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/resnet18_pre_up1_s0.keras")
    parser.add_argument("--original", default="data/processed/mstar_afrl.npz")
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def make_grad_model(model):
    """Return a model producing the ResNet feature map and final class logits."""
    backbones = [
        layer for layer in model.layers
        if isinstance(layer, keras.Model) and len(layer.output.shape) == 4
    ]
    if not backbones:
        raise ValueError("Could not find the ResNet backbone in the model.")

    backbone = backbones[0]
    input_shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
    inputs = keras.Input(shape=input_shape[1:])

    x = inputs
    features = None

    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue

        # The ResNet model repeats its grayscale input into three channels.
        if isinstance(layer, keras.layers.Concatenate):
            x = layer([x, x, x])
        else:
            x = layer(x)

        if layer is backbone:
            features = x

    if features is None:
        raise ValueError("Could not capture the ResNet backbone feature map.")

    return keras.Model(inputs, [features, x])

def gradcam_batch(grad_model, images):
    """Calculate one 0–1 Grad-CAM map per image, for its predicted class."""
    images = tf.convert_to_tensor(images, dtype=tf.float32)

    with tf.GradientTape() as tape:
        features, logits = grad_model(images, training=False)
        predictions = tf.argmax(logits, axis=1)
        class_scores = tf.gather(logits, predictions, batch_dims=1)

    gradients = tape.gradient(class_scores, features)
    if gradients is None:
        raise ValueError("Could not calculate gradients for the selected feature map.")

    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    cams = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))
    cams /= tf.reduce_max(cams, axis=(1, 2), keepdims=True) + 1e-8
    cams = tf.image.resize(cams[..., None], (CROP, CROP), method="bilinear")[..., 0]

    return cams.numpy(), predictions.numpy()


def predict_with_gradcam(grad_model, images, batch_size):
    cams, predictions = [], []
    for start in range(0, len(images), batch_size):
        batch_cams, batch_predictions = gradcam_batch(
            grad_model, images[start:start + batch_size]
        )
        cams.append(batch_cams)
        predictions.append(batch_predictions)

    return np.concatenate(cams), np.concatenate(predictions)


def main():
    args = parse_args()
    original_path = Path(args.original)
    model_path = Path(args.model)

    for path in (original_path, model_path):
        if not path.exists():
            raise SystemExit(f"Not found: {path}")

    # Load AFRL data and calculate normalisation from the original training split.
    with np.load(original_path, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"].astype(np.int64)
        split = data["split"].astype(str)
        classes = [str(c) for c in data["classes"]]
        metadata = {
            key: data[key]
            for key in METADATA_KEYS
            if key in data.files
        }

    train = split == "train"
    test = split == "test"
    mean, std = float(X[train].mean()), float(X[train].std())
    if std == 0:
        raise SystemExit("Training-split standard deviation is zero.")

    y_test = y[test]
    test_images = X[test]

    # Load the vehicle-plus-shadow masks used for the Grad-CAM focus summary.
    masks_path = original_path.parent / f"{original_path.stem}_masks.npz"
    if not masks_path.exists():
        raise SystemExit(f"Mask file not found: {masks_path}")

    with np.load(masks_path, allow_pickle=False) as mask_data:
        mask = mask_data["mask"][test, START:START + CROP, START:START + CROP]
        fallback = mask_data["fallback"].astype(bool)[test]

    # Centre-crop and normalise each test condition using the same training stats.
    images = {}
    for condition, suffix in CONDITIONS.items():
        if suffix:
            path = original_path.with_name(f"{original_path.stem}{suffix}.npz")
            if not path.exists():
                raise SystemExit(f"Masked dataset not found: {path}")

            with np.load(path, allow_pickle=False) as variant:
                mismatches = [
                    key for key, values in metadata.items()
                    if key not in variant.files
                    or not np.array_equal(values, variant[key])
                ]
                if mismatches:
                    raise SystemExit(
                        f"{path.name} is not row-aligned; metadata differs for {mismatches}"
                    )
                condition_images = variant["X"][test]
        else:
            condition_images = test_images

        cropped = condition_images[
            :, START:START + CROP, START:START + CROP
        ].astype(np.float32)
        images[condition] = ((cropped - mean) / std)[..., None]

    model = keras.models.load_model(model_path, compile=False)
    input_shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
    if tuple(input_shape[1:]) != (CROP, CROP, 1):
        raise SystemExit(
            f"Expected model input (None, {CROP}, {CROP}, 1), got {input_shape}"
        )

    grad_model = make_grad_model(model)
    cams, predictions = {}, {}

    for condition in CONDITIONS:
        cams[condition], predictions[condition] = predict_with_gradcam(
            grad_model, images[condition], args.batch_size
        )

    # Compare Grad-CAM heat inside the vehicle-plus-shadow mask.
    correct = (predictions["original"] == y_test) & ~fallback
    mask_area = mask.mean(axis=(1, 2))
    heat_in_mask = (
        (cams["original"] * mask).sum(axis=(1, 2))
        / (cams["original"].sum(axis=(1, 2)) + 1e-8)
    )

    focus = {}
    print(f"{'class':10s} {'n':>4s} {'mask area':>12s} {'heat in mask':>14s} {'ratio':>8s}")
    for class_id, class_name in enumerate(classes):
        selected = correct & (y_test == class_id)
        if not selected.any():
            continue

        area_share = float(mask_area[selected].mean())
        heat_share = float(heat_in_mask[selected].mean())
        ratio = heat_share / area_share if area_share > 0 else None

        focus[class_name] = {
            "n": int(selected.sum()),
            "mask_area_share": area_share,
            "gradcam_share_in_mask": heat_share,
            "ratio": ratio,
        }
        ratio_text = f"{ratio:.2f}" if ratio is not None else "n/a"
        print(
            f"{class_name:10s} {selected.sum():4d} "
            f"{area_share:12.3f} {heat_share:14.3f} {ratio_text:>8s}"
        )

    # Plot the first correctly classified original test image for each class.
    picks = [
        int(np.where(correct & (y_test == class_id))[0][0])
        for class_id in range(len(classes))
        if np.any(correct & (y_test == class_id))
    ]

    rows = max(1, (len(picks) + 1) // 2)
    fig, axes = plt.subplots(rows, 6, figsize=(14, 2.5 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")

    for n, index in enumerate(picks):
        row, first_col = n // 2, 3 * (n % 2)
        original_image = np.log10(images["original"][index, :, :, 0] * std + mean + 1e-3)
        vmin, vmax = np.percentile(original_image, [1, 99.8])

        for col, condition in enumerate(CONDITIONS):
            axis = axes[row, first_col + col]
            raw_image = images[condition][index, :, :, 0] * std + mean
            axis.imshow(np.log10(raw_image + 1e-3), cmap="gray", vmin=vmin, vmax=vmax)
            axis.imshow(cams[condition][index], cmap="jet", alpha=0.4, vmin=0, vmax=1)
            axis.set_title(
                f"{classes[y_test[index]]} | {condition}\n"
                f"predicted {classes[predictions[condition][index]]}",
                fontsize=8,
            )
            axis.axis("off")

    plt.tight_layout()
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    figure_path = results_dir / f"{model_path.stem}_gradcam.png"
    fig.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    json_path = results_dir / f"{model_path.stem}_gradcam_focus.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model": str(model_path),
                "n_test": int(len(y_test)),
                "n_used": int(correct.sum()),
                "per_class": focus,
                "note": (
                    "Grad-CAM uses the final ResNet backbone feature map, "
                    "upsampled to 88x88. Focus uses correctly classified original "
                    "test images without fallback masks."
                ),
            },
            file,
            indent=2,
        )

    print(f"Saved {figure_path} and {json_path}")


if __name__ == "__main__":
    main()