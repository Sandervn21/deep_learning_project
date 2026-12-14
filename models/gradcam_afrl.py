
"""Create a Grad-CAM overlay for one AFRL test image.

Run from the repository root:
    python src/gradcam_afrl.py

Requires the trained model and prepared dataset:
    models/aconvnet_afrl.keras
    data/processed/mstar_afrl.npz
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save the figure without opening a plotting window.
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

# Match the preprocessing and model settings in src/model_new.py.
CROP = 88
TEST_IMAGE_NUMBER = 0  # 0 means the first image in the test split.

DATA_PATH = Path("data/processed/mstar_afrl.npz")
MODEL_PATH = Path("models/aconvnet_afrl.keras")
OUTPUT_PATH = Path("results/gradcam_afrl.png")


def make_gradcam_heatmap(image_batch, grad_model, class_index=None):
    """Calculate Grad-CAM for one image and one output class."""
    with tf.GradientTape() as tape:
        conv_features, logits = grad_model(image_batch, training=False)

        # By default, explain the model's predicted class.
        if class_index is None:
            class_index = int(tf.argmax(logits[0]).numpy())

        # The model outputs class scores (logits), not probabilities.
        class_score = logits[:, class_index]

    # How much does each feature-map value affect this class score?
    gradients = tape.gradient(class_score, conv_features)

    # Average each channel's gradients over its height and width.
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)

    # Combine the feature maps using those importance weights.
    heatmap = tf.reduce_sum(channel_weights * conv_features, axis=-1)[0]

    # Keep locations that support the selected class, then scale to 0–1.
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy(), logits.numpy()[0], class_index


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    # Load the same arrays used by model_new.py.
    data = np.load(DATA_PATH)
    X = data["X"][..., None]  # (number of images, 128, 128, 1)
    y = data["y"]
    split = data["split"]
    classes = [str(c) for c in data["classes"]]

    # Recalculate normalization statistics from training images only.
    train_images = X[split == "train"]
    mean = train_images.mean()
    std = train_images.std()

    # Select an image from the test split.
    test_indices = np.where(split == "test")[0]
    if TEST_IMAGE_NUMBER >= len(test_indices):
        raise IndexError(
            f"TEST_IMAGE_NUMBER={TEST_IMAGE_NUMBER}, but there are "
            f"only {len(test_indices)} test images."
        )
    image_index = test_indices[TEST_IMAGE_NUMBER]

    # Keep the raw crop for display; standardize the crop for model input.
    start = (128 - CROP) // 2
    end = start + CROP
    raw_image = X[image_index, start:end, start:end, 0]
    model_image = (X[image_index] - mean) / std
    model_image = model_image[start:end, start:end, :]
    image_batch = tf.convert_to_tensor(model_image[None, ...], dtype=tf.float32)

    # Load the already-trained network. This script does not retrain it.
    model = tf.keras.models.load_model(MODEL_PATH)

    # The final class-score convolution has a 1x1 map. Use the 64-filter
    # convolution instead: it has a 14x14 map and gives a less coarse overlay.
    target_layer = next(
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D) and layer.filters == 64
    )
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )

    heatmap, logits, explained_class = make_gradcam_heatmap(
        image_batch, grad_model
    )
    predicted_class = int(np.argmax(logits))
    true_class = int(y[image_index])

    # Resize the small feature-map heatmap to align with the 88x88 image crop.
    heatmap = tf.image.resize(
        heatmap[..., np.newaxis], (CROP, CROP), method="bilinear"
    ).numpy().squeeze()

    # Draw the radar image and overlay the class-relevant regions.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(raw_image, cmap="gray")
    ax.imshow(heatmap, cmap="jet", alpha=0.40, vmin=0, vmax=1)
    ax.set_title(
        f"True: {classes[true_class]} | "
        f"Predicted: {classes[predicted_class]} | "
        f"Explained: {classes[explained_class]}"
    )
    ax.axis("off")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"True class:      {classes[true_class]}")
    print(f"Predicted class: {classes[predicted_class]}")
    print(f"Grad-CAM class:  {classes[explained_class]}")
    print(f"Saved heatmap:   {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
