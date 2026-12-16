import numpy as np
import tensorflow as tf
import keras_hub  # Needed to load the saved ResNetBackbone model

CROP = 88
START = (128 - CROP) // 2
MODEL_PATH = "models/resnet18_pre_up1_s0.keras"  # Change to your saved model filename

d = np.load("data/processed/mstar_afrl.npz", allow_pickle=False)
X, y = d["X"], d["y"].astype(int)
split = d["split"].astype(str)
azimuth = d["azimuth"].astype(float) % 360

# Use the original training split's statistics, as in the ResNet training script.
x_train = X[split == "train"].astype(np.float32)
mean, std = float(x_train.mean()), float(x_train.std())

# Centre-crop and normalise the test images.
test = split == "test"
x_test = X[test].astype(np.float32)
x_test = x_test[:, START:START + CROP, START:START + CROP]
x_test = ((x_test - mean) / std)[..., None]

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
pred = model.predict(x_test, batch_size=128, verbose=0).argmax(axis=1)

# Accuracy by 45-degree azimuth sector.
bins = (azimuth[test] // 45).astype(int)
y_test = y[test]

for b in range(8):
    selected = bins == b
    accuracy = (pred[selected] == y_test[selected]).mean() if selected.any() else float("nan")
    print(
        f"{b * 45:3d}-{b * 45 + 45:3d} deg  "
        f"n={selected.sum():4d}  acc={accuracy:.3f}"
    )