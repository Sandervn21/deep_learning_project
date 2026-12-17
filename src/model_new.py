import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, initializers

# ---- settings (Chen et al. 2016, released training configuration) ----
CROP = 88            # 88x88 random crops from the 128x128 chips
REPEAT = 10          # each training image is seen 10x per epoch, with different crops
BATCH = 100
LR = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 0.004
EPOCHS = 100
keras.utils.set_random_seed(0)

# ---- data ----
d = np.load("data/processed/mstar_afrl.npz")
X = d["X"][..., None]                      # (N, 128, 128, 1), raw radar magnitude
y, split = d["y"], d["split"]
classes = [str(c) for c in d["classes"]]

xtr, ytr = X[split == "train"], y[split == "train"]
xva, yva = X[split == "val"], y[split == "val"]
xte, yte = X[split == "test"], y[split == "test"]
print("train / val / test:", len(xtr), len(xva), len(xte))

mean, std = xtr.mean(), xtr.std()          # standardise with training statistics only
xtr, xva, xte = [(x - mean) / std for x in (xtr, xva, xte)]

lo = (128 - CROP) // 2
def centre(x):                             # val/test: fixed centre crop
    return x[:, lo:lo + CROP, lo:lo + CROP, :]
xva, xte = centre(xva), centre(xte)

def random_crop(x, label):                 # train: new random crop every time
    return tf.image.random_crop(x, (CROP, CROP, 1)), label

train_ds = (tf.data.Dataset.from_tensor_slices((xtr, ytr))
            .shuffle(len(xtr))
            .map(random_crop)
            .batch(BATCH)
            .repeat(REPEAT))               # one "epoch" = REPEAT passes over the data

# ---- model: A-ConvNets (all-convolutional, no fully connected layers) ----
def conv(filters, size, bias=0.1, **kwargs):
    return layers.Conv2D(
        filters, size,
        kernel_initializer=initializers.RandomNormal(stddev=0.01),
        bias_initializer=initializers.Constant(bias),
        kernel_regularizer=regularizers.l2(WEIGHT_DECAY / 2),
        **kwargs)

model = keras.Sequential([
    keras.Input((CROP, CROP, 1)),
    conv(16, 5, activation="relu"),  layers.MaxPooling2D(2),   # 88 -> 84 -> 42
    conv(32, 5, activation="relu"),  layers.MaxPooling2D(2),   # 42 -> 38 -> 19
    conv(64, 6, activation="relu"),  layers.MaxPooling2D(2),   # 19 -> 14 -> 7
    conv(128, 5, activation="relu"), layers.Dropout(0.5),      # 7 -> 3
    conv(len(classes), 3, bias=0.0),                           # 3 -> 1 (class scores)
    layers.Flatten(),
])
model.compile(
    optimizer=keras.optimizers.SGD(learning_rate=LR, momentum=MOMENTUM),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"])
model.summary()

# ---- training as described by Chen et al. (2016, sections III-D and III-E) ----
# Learning rate 0.001, x0.1 after 50 epochs; the weights of the epoch with the best
# validation accuracy are kept ("early stopping" in Chen's sense). Chen does not report
# the total number of epochs; we use EPOCHS = 100.
import tempfile
best_file = str(Path(tempfile.gettempdir()) / "aconvnet_afrl_best.weights.h5")
lr_drop = keras.callbacks.LearningRateScheduler(lambda epoch: LR if epoch < 50 else LR * 0.1)
best = keras.callbacks.ModelCheckpoint(best_file, monitor="val_accuracy",
                                       save_best_only=True, save_weights_only=True)
history = model.fit(train_ds, validation_data=(xva, yva), epochs=EPOCHS, callbacks=[lr_drop, best])
model.load_weights(best_file)
print("best epoch:", int(np.argmax(history.history["val_accuracy"])) + 1)

# ---- test (15 degrees) ----
pred = model.predict(xte).argmax(1)
cm = tf.math.confusion_matrix(yte, pred, num_classes=len(classes)).numpy()
acc = np.trace(cm) / cm.sum()
prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
rec = np.diag(cm) / np.maximum(cm.sum(1), 1)

print(f"\nTEST accuracy: {acc:.4f}  (n = {cm.sum()})")
for c, p, r in zip(classes, prec, rec):
    print(f"{c:8s} precision {p:.3f}  recall {r:.3f}")
print("confusion matrix (rows = true, columns = predicted):")
print(cm)

Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
json.dump({"test_acc": float(acc), "classes": classes, "confusion_matrix": cm.tolist()},
          open("results/aconvnet_afrl.json", "w"), indent=2)
model.save("models/aconvnet_afrl.keras")

import matplotlib
matplotlib.use("Agg")                  # save to file, no window needed
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
epochs = range(1, len(history.history["accuracy"]) + 1)

ax[0].plot(epochs, history.history["accuracy"], label="train")
ax[0].plot(epochs, history.history["val_accuracy"], label="validation")
ax[0].set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
ax[0].legend()

ax[1].plot(epochs, history.history["loss"], label="train")
ax[1].plot(epochs, history.history["val_loss"], label="validation")
ax[1].set(xlabel="Epoch", ylabel="Loss", title="Loss")
ax[1].legend()

plt.tight_layout()
plt.savefig("results/training_curves.png", dpi=150)
print("saved results/training_curves.png")