"""Create and save a Grad-CAM overlay for one AFRL test image.

Run from the repository root:
    python models/gradcam_afrl.py

Required files:
    data/processed/mstar_afrl.npz
    models/aconvnet_afrl.keras
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

# Settings matching the AFRL model's input preprocessing.
CROP = 88
TEST_IMAGE_NUMBER = 0  # 0 = first image in the test split.

DATA_PATH = Path("data/processed/mstar_afrl.npz")
MODEL_PATH = Path("models/aconvnet_afrl.keras")
OUTPUT_PATH = Path("results/gradcam_afrl.png")


def make_grad_model(model, target_layer):
    """Return a model producing target-layer features and final predictions.

    This rebuilds the computation graph by reusing the loaded layers and
    weights. It avoids model.output, which can be undefined for a loaded
    Sequential model in Keras 3.
    """
    grad_input = tf.keras.Input(shape=(CROP, CROP, 1))
    x = grad_input
    target_features = None

    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        x = layer(x)
        if layer is target_layer:
            target_features = x

    if target_features is None:
        raise ValueError("Could not find the selected convolution layer.")

    return tf.keras.Model(
        inputs=grad_input,
        outputs=[target_features, x],
    )


def make_gradcam_heatmap(image_batch, grad_model, class_index=None):
    """Calculate a Grad-CAM heatmap for one image."""
    with tf.GradientTape() as tape:
        conv_features, class_scores = grad_model(image_batch, training=False)

        # Explain the predicted class unless another class is specified.
        if class_index is None:
            class_index = int(tf.argmax(class_scores[0]).numpy())

        score = class_scores[:, class_index]

    # Find how the selected class score changes with the feature maps.
    gradients = tape.gradient(score, conv_features)

    # Average gradients over each feature map's height and width.
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)

    # Weight and combine the feature maps.
    heatmap = tf.reduce_sum(channel_weights * conv_features, axis=-1)[0]

    # Show positive evidence only and scale values from 0 to 1.
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy(), class_scores.numpy()[0], class_index


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    # Load prepared data.
    data = np.load(DATA_PATH)
    X = data["X"][..., np.newaxis]  # (images, 128, 128, 1)
    y = data["y"]
    split = data["split"]
    classes = [str(c) for c in data["classes"]]

    # Calculate normalization statistics from training data only.
    training_images = X[split == "train"]
    mean = training_images.mean()
    std = training_images.std()

    # Choose one test image.
    test_indices = np.where(split == "test")[0]
    if len(test_indices) == 0:
        raise ValueError("No test images were found in the split array.")
    if not 0 <= TEST_IMAGE_NUMBER < len(test_indices):
        raise IndexError(
            f"TEST_IMAGE_NUMBER must be between 0 and {len(test_indices) - 1}."
        )
    image_index = test_indices[TEST_IMAGE_NUMBER]

    # Center-crop the image. Keep raw pixels for display and normalize the
    # model input using the training-set statistics.
    start = (128 - CROP) // 2
    end = start + CROP
    raw_image = X[image_index, start:end, start:end, 0]
    model_image = (X[image_index] - mean) / std
    model_image = model_image[start:end, start:end, :]
    image_batch = tf.convert_to_tensor(model_image[np.newaxis, ...], dtype=tf.float32)

    # Load the trained model; no training takes place in this script.
    model = tf.keras.models.load_model(MODEL_PATH)

    # Use the 64-filter convolution layer, which keeps a 14x14 spatial map.
    target_layer = next(
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D) and layer.filters == 64
    )
    grad_model = make_grad_model(model, target_layer)

    heatmap, scores, explained_class = make_gradcam_heatmap(
        image_batch, grad_model
    )
    predicted_class = int(np.argmax(scores))
    true_class = int(y[image_index])

    # Enlarge the heatmap to overlay it on the 88x88 input crop.
    heatmap = tf.image.resize(
        heatmap[..., np.newaxis], (CROP, CROP), method="bilinear"
    ).numpy().squeeze()

    # Save the radar image with the heatmap overlay.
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
