import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import matplotlib
matplotlib.use("Agg")            # draw to a file, no window needed
import matplotlib.pyplot as plt

# ---- settings ----
CROP, REPEAT, BATCH, WD = 88, 10, 100, 0.004

p = argparse.ArgumentParser()
p.add_argument("--classes", type=int, choices=[7, 8], default=7)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--patience", type=int, default=15)
p.add_argument("--lr", type=float, default=0.01)
args = p.parse_args()

keras.utils.set_random_seed(args.seed)
tag = f"acn_keras_{args.classes}c_seed{args.seed}"

# ---- data ----
d = np.load("data/processed/mstar_kaggle.npz")
X, y_all, split, classes = d["X"], d["y"], d["split"], [str(c) for c in d["classes"]]
keep = [c for c in classes if args.classes == 8 or c != "SLICY"]
new_id = {classes.index(c): i for i, c in enumerate(keep)}
y_all = np.array([new_id.get(int(v), -1) for v in y_all])

def get(s):
    m = (split == s) & (y_all >= 0)
    x = (X[m].astype("float32") / 255.0)[..., None]   # (N, 128, 128, 1)
    return x, y_all[m].astype("int64")

xtr, ytr = get("train")
xva, yva = get("val")
xte, yte = get("test")
mean, std = xtr.mean(), xtr.std()
xtr, xva, xte = [(x - mean) / std for x in (xtr, xva, xte)]
print("classes:", keep)
print("train / val / test:", len(xtr), len(xva), len(xte))

# ---- cropping: random for training, centre for val/test ----
lo = (128 - CROP) // 2
def centre(x):
    return x[:, lo:lo + CROP, lo:lo + CROP, :]

xva, xte = centre(xva), centre(xte)

def rand_crop(x, y):
    return tf.image.random_crop(x, (CROP, CROP, 1)), y

train_ds = (tf.data.Dataset.from_tensor_slices((xtr, ytr))
            .repeat(REPEAT).shuffle(len(xtr) * REPEAT)
            .map(rand_crop, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(BATCH).prefetch(1))

# ---- model: A-ConvNets ----
def a_convnet(n_classes):
    reg = regularizers.l2(WD / 2)
    conv = lambda f, k: layers.Conv2D(f, k, activation="relu", kernel_regularizer=reg)
    return keras.Sequential([
        layers.Input(shape=(CROP, CROP, 1)),
        conv(16, 5), layers.MaxPooling2D(2),     # 88 -> 84 -> 42
        conv(32, 5), layers.MaxPooling2D(2),     # 42 -> 38 -> 19
        conv(64, 6), layers.MaxPooling2D(2),     # 19 -> 14 -> 7
        conv(128, 5), layers.Dropout(0.5),       # 7 -> 3
        layers.Conv2D(n_classes, 3, kernel_regularizer=reg),   # 3 -> 1
        layers.Flatten(),                        # logits
    ])

model = a_convnet(len(keep))
print("output shape:", model.output_shape)       # should be (None, 7) or (None, 8)
model.compile(
    optimizer=keras.optimizers.SGD(learning_rate=args.lr, momentum=0.9),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

# ---- training with early stopping on validation accuracy ----
hist = model.fit(
    train_ds, validation_data=(xva, yva), epochs=args.epochs,
    callbacks=[keras.callbacks.EarlyStopping(monitor="val_accuracy",
                                             patience=args.patience,
                                             restore_best_weights=True)],
)
best_epoch = int(np.argmax(hist.history["val_accuracy"])) + 1
best_acc = float(max(hist.history["val_accuracy"]))
print(f"best epoch {best_epoch} | val acc {best_acc:.4f}")

# ---- plots ----
Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
h = hist.history
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

ax[0].plot(h["loss"], label="loss")
ax[0].plot(h["val_loss"], label="val_loss")
ax[0].axvline(best_epoch - 1, color="grey", ls="--", lw=0.8, label="best epoch")
ax[0].set_xlabel("epoch"); ax[0].legend()

ax[1].plot(h["accuracy"], label="accuracy")
ax[1].plot(h["val_accuracy"], label="val_accuracy")
ax[1].axvline(best_epoch - 1, color="grey", ls="--", lw=0.8, label="best epoch")
ax[1].set_xlabel("epoch"); ax[1].legend()

plt.tight_layout()
plt.savefig(f"results/{tag}_curves.png", dpi=150)
plt.close()

# ---- test ----
def metrics(y_true, y_pred, k):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return cm, prec, rec, f1

pred = model.predict(xte, batch_size=500).argmax(1)
k = len(keep)
cm, prec, rec, f1 = metrics(yte, pred, k)
res = {"run": tag, "classes": keep, "best_epoch": best_epoch, "val_acc": best_acc,
       "test_acc": float(np.trace(cm) / cm.sum()), "test_macro_f1": float(f1.mean()),
       "majority_baseline": float(cm.sum(1).max() / cm.sum()),
       "per_class_f1": dict(zip(keep, f1.round(4).tolist())),
       "confusion_matrix": cm.tolist(), "n_test": int(cm.sum())}
if "SLICY" in keep:
    s = keep.index("SLICY")
    rows = [i for i in range(k) if i != s]
    res["test_acc_without_slicy"] = float(cm[rows, rows].sum() / cm[rows].sum())

print("\nTEST RESULTS")
print(f"accuracy {res['test_acc']:.4f} | macro F1 {res['test_macro_f1']:.4f} | "
      f"majority baseline {res['majority_baseline']:.4f}")
if "test_acc_without_slicy" in res:
    print(f"accuracy without SLICY images: {res['test_acc_without_slicy']:.4f}")
for c, a, b, f in zip(keep, prec, rec, f1):
    print(f"{c:10s} precision {a:.3f} recall {b:.3f} F1 {f:.3f}")
print("confusion matrix (rows = true, columns = predicted):")
print(cm)

json.dump(res, open(f"results/{tag}.json", "w"), indent=2)
model.save(f"models/{tag}.keras")
json.dump({"mean": float(mean), "std": float(std), "classes": keep},
          open(f"models/{tag}_norm.json", "w"))
print("saved results/" + tag + ".json, results/" + tag + "_curves.png and models/" + tag + ".keras")