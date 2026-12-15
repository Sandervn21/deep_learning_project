import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import keras_hub
from tensorflow import keras
from tensorflow.keras import layers

# ---- settings ----
PRETRAINED = True    # False = same ResNet-18, random weights (from-scratch control)
SEED = 0
UPSAMPLE = 1         # 1 = native 88x88; 2 = resize to 176x176 inside the model
CROP = 88
REPEAT = 2
BATCH = 100
LR_HEAD = 1e-3       # stage 1: only the new classification layer is trained
LR_FULL = 1e-4     # stage 2: whole network is fine-tuned
WEIGHT_DECAY = 1e-4
EPOCHS_HEAD = 5
EPOCHS_FULL = 15
PATIENCE = 10
keras.utils.set_random_seed(SEED)
tag = f"resnet18_{'pre' if PRETRAINED else 'scratch'}_up{UPSAMPLE}_s{SEED}"

# ---- data (identical to the A-ConvNets script) ----
d = np.load("data/processed/mstar_afrl.npz")
X = d["X"][..., None]
y, split = d["y"], d["split"]
classes = [str(c) for c in d["classes"]]

xtr, ytr = X[split == "train"], y[split == "train"]
xva, yva = X[split == "val"], y[split == "val"]
xte, yte = X[split == "test"], y[split == "test"]
print("train / val / test:", len(xtr), len(xva), len(xte))

mean, std = xtr.mean(), xtr.std()
xtr, xva, xte = [(x - mean) / std for x in (xtr, xva, xte)]

lo = (128 - CROP) // 2
def centre(x):
    return x[:, lo:lo + CROP, lo:lo + CROP, :]
xva, xte = centre(xva), centre(xte)

def random_crop(x, label):
    return tf.image.random_crop(x, (CROP, CROP, 1)), label

train_ds = (tf.data.Dataset.from_tensor_slices((xtr, ytr))
            .shuffle(len(xtr))
            .map(random_crop)
            .batch(BATCH)
            .repeat(REPEAT))

# ---- model: ResNet-18 backbone + new head ----
backbone = keras_hub.models.ResNetBackbone.from_preset("resnet_18_imagenet")
if not PRETRAINED:   # same architecture, freshly initialised weights
    backbone = keras_hub.models.ResNetBackbone.from_config(backbone.get_config())

inputs = keras.Input((CROP, CROP, 1))
x = layers.Concatenate()([inputs, inputs, inputs])   # grey -> 3 channels
if UPSAMPLE > 1:
    x = layers.Resizing(CROP * UPSAMPLE, CROP * UPSAMPLE)(x)
x = backbone(x)                                      # feature map, 512 channels
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(classes))(x)              # logits, one per class
model = keras.Model(inputs, outputs)

def compile_model(lr):
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=WEIGHT_DECAY),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"])

def stopper():
    return keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=PATIENCE,
                                         restore_best_weights=True)

# ---- stage 1: train the head only (pretrained backbone only) ----
hist = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
def keep(h):
    for k in hist: hist[k] += h.history[k]

if PRETRAINED:
    backbone.trainable = False
    compile_model(LR_HEAD)
    keep(model.fit(train_ds, validation_data=(xva, yva), epochs=EPOCHS_HEAD))

# ---- stage 2: fine-tune everything ----
backbone.trainable = True
compile_model(LR_FULL if PRETRAINED else LR_HEAD)    # scratch needs the higher rate
model.summary()
keep(model.fit(train_ds, validation_data=(xva, yva), epochs=EPOCHS_FULL,
               callbacks=[stopper()]))

# ---- test (15 degrees) ----
pred = model.predict(xte).argmax(1)
cm = tf.math.confusion_matrix(yte, pred, num_classes=len(classes)).numpy()

def scores(cm, idx):
    """Accuracy and per-class precision/recall/F1, using only true rows in idx."""
    c = np.zeros_like(cm); c[idx, :] = cm[idx, :]
    acc = np.trace(c) / c.sum()
    prec = np.diag(c) / np.maximum(c.sum(0), 1)
    rec = np.diag(c) / np.maximum(c.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return acc, prec[idx], rec[idx], f1[idx], f1[idx].mean()

all_idx = list(range(len(classes)))
veh_idx = [i for i, c in enumerate(classes) if c != "SLICY"]
out = {"model": tag, "classes": classes, "confusion_matrix": cm.tolist()}
for name, idx in [("all classes", all_idx), ("without SLICY", veh_idx)]:
    acc, p, r, f1, mf1 = scores(cm, idx)
    print(f"\nTEST accuracy ({name}): {acc:.4f}   macro F1: {mf1:.4f}")
    for i, pi, ri, fi in zip(idx, p, r, f1):
        print(f"{classes[i]:8s} precision {pi:.3f}  recall {ri:.3f}  F1 {fi:.3f}")
    out[name] = {"acc": float(acc), "macro_f1": float(mf1)}
print("confusion matrix (rows = true, columns = predicted):")
print(cm)

Path("results").mkdir(exist_ok=True); Path("models").mkdir(exist_ok=True)
json.dump(out, open(f"results/{tag}.json", "w"), indent=2)
model.save(f"models/{tag}.keras")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ep = range(1, len(hist["accuracy"]) + 1)
for a, k, t in [(ax[0], "accuracy", "Accuracy"), (ax[1], "loss", "Loss")]:
    a.plot(ep, hist[k], label="train"); a.plot(ep, hist["val_" + k], label="validation")
    a.set(xlabel="Epoch", ylabel=t, title=t); a.legend()
    if PRETRAINED: a.axvline(EPOCHS_HEAD + 0.5, ls="--", c="grey")   # stage 1 | stage 2
plt.tight_layout(); plt.savefig(f"results/{tag}_curves.png", dpi=150)