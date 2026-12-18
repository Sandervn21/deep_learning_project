"""Week 3, part 1: A-ConvNets trained on very few images per vehicle type.

Same network and optimiser as model_new.py (Chen et al. 2016), but trained on only
K = 1, 5 or 10 images per vehicle type (17 deg), each with 3 different random draws
(seeds). Tested on the full 15-deg test set (2,425 images).

Why: Li et al. (2025, Table VI) show this "few-shot" setting is where MSTAR is still
hard, and it gives a fair comparison with the AI model, which gets 1 example image
per vehicle type in the one-shot prompt (week 3, part 2). The exact images used for
K = 1, seed 0 are saved, so the one-shot prompt can use the SAME examples.

Run from the project folder:
    python src/train_fewshot.py                 # all K and seeds
    python src/train_fewshot.py --k 1 --seeds 0 # one run

Output:
    results/fewshot_summary.json          per K: mean and spread over seeds; under "runs":
                                          every run (accuracy, macro F1, confusion matrix,
                                          the training images used)
    models/aconvnet_fewshot_k{K}_s0.keras the seed-0 model for each K (used in part 2)

Differences from model_new.py (and why):
- No validation set / early stopping: with 1-10 labelled images per type there is
  no data to spare. Instead a fixed schedule: STEPS updates, learning rate x0.1
  halfway (as Chen does after 50 of 100 epochs).
- Normalisation uses the mean/std of the K training images only (nothing else is
  "known" to a model trained on K images).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, initializers

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--steps", type=int, default=1000, help="number of training updates")
ap.add_argument("--data", default="data/processed/mstar_afrl.npz")
args = ap.parse_args()

# ---- settings ----
# Same network, crops, batch size and weight decay as model_new.py (Chen et al. 2016).
# Two training choices differ, on purpose: with Chen's start values (normal, sd 0.01)
# and plain SGD the network did not learn AT ALL from 10 images in 2000 steps (train
# loss stayed at ln(10) = 2.30, test accuracy 11.8% = chance). With He start values
# and Adam it does learn, so the few-shot results measure the data, not a stuck start.
CROP = 88
BATCH = 100
LR = 0.001
WEIGHT_DECAY = 0.004

d = np.load(args.data)
X = d["X"][..., None].astype(np.float32)
y, split = d["y"], d["split"]
names = d["names"]
classes = [str(c) for c in d["classes"]]
K_CLASSES = len(classes)
pool = np.where(split != "test")[0]          # all 17-deg images (train + val)
te = np.where(split == "test")[0]
lo = (128 - CROP) // 2
x_test_raw = X[te][:, lo:lo + CROP, lo:lo + CROP, :]
y_test = y[te]


def build():
    def conv(filters, size, bias=0.0, **kw):
        return layers.Conv2D(filters, size,
                             kernel_initializer="he_normal",
                             bias_initializer=initializers.Constant(bias),
                             kernel_regularizer=regularizers.l2(WEIGHT_DECAY / 2), **kw)
    return keras.Sequential([
        keras.Input((CROP, CROP, 1)),
        conv(16, 5, activation="relu"),  layers.MaxPooling2D(2),
        conv(32, 5, activation="relu"),  layers.MaxPooling2D(2),
        conv(64, 6, activation="relu"),  layers.MaxPooling2D(2),
        conv(128, 5, activation="relu"), layers.Dropout(0.5),
        conv(K_CLASSES, 3, bias=0.0),
        layers.Flatten(),
    ])


def scores(y_true, y_pred):
    cm = np.zeros((K_CLASSES, K_CLASSES), int)
    np.add.at(cm, (y_true, y_pred), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(np.trace(cm) / cm.sum()), float(f1.mean()), rec, cm


def run(k, seed):
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(pool[y[pool] == c], k, replace=False)
                          for c in range(K_CLASSES)])
    xtr, ytr = X[idx], y[idx]
    mean, std = float(xtr.mean()), float(xtr.std())
    xtr = (xtr - mean) / std
    xte = (x_test_raw - mean) / std

    def random_crop(x, label):
        return tf.image.random_crop(x, (CROP, CROP, 1)), label
    ds = (tf.data.Dataset.from_tensor_slices((xtr, ytr))
          .repeat().shuffle(len(xtr) * 4, seed=seed).map(random_crop)
          .batch(BATCH).take(args.steps))

    model = build()
    sched = keras.optimizers.schedules.PiecewiseConstantDecay([args.steps // 2], [LR, LR * 0.1])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=sched),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    hist = model.fit(ds, epochs=1, verbose=0)
    pred = model.predict(xte, batch_size=500, verbose=0).argmax(1)
    acc, mf1, rec, cm = scores(y_test, pred)
    res = {"k_per_class": k, "seed": seed, "n_train": int(len(idx)), "steps": args.steps,
           "test_acc": acc, "test_macro_f1": mf1,
           "per_class_recall": dict(zip(classes, rec.round(4).tolist())),
           "final_train_loss": float(hist.history["loss"][-1]),
           "normalization": {"mean": mean, "std": std, "source": "the k training images only"},
           "train_images": names[idx].tolist(), "classes": classes,
           "confusion_matrix": cm.tolist(), "n_test": int(cm.sum())}
    if seed == 0:
        Path("models").mkdir(exist_ok=True)
        model.save(f"models/aconvnet_fewshot_k{k}_s0.keras")
        json.dump(res["normalization"], open(f"models/aconvnet_fewshot_k{k}_s0_norm.json", "w"))
    print(f"K={k:2d} seed={seed}  train images={len(idx):3d}  test acc {acc:.4f}  macro F1 {mf1:.4f}")
    return res


Path("results").mkdir(exist_ok=True)
OUT = Path("results/fewshot_summary.json")
summary = json.load(open(OUT)) if OUT.exists() else {}
summary.setdefault("runs", {})
for k in args.k:
    runs = [run(k, s) for s in args.seeds]
    for r in runs:
        summary["runs"][f"k{k}_s{r['seed']}"] = r
    accs = np.array([r["test_acc"] for r in runs])
    f1s = np.array([r["test_macro_f1"] for r in runs])
    summary[str(k)] = {"test_acc_mean": float(accs.mean()), "test_acc_sd": float(accs.std()),
                       "macro_f1_mean": float(f1s.mean()), "seeds": args.seeds,
                       "test_acc_per_seed": accs.round(4).tolist()}
    print(f"  K={k}: mean accuracy {accs.mean():.4f} (sd {accs.std():.4f}) over {len(args.seeds)} seeds")

summary["chance_level"] = 1 / K_CLASSES
json.dump(summary, open(OUT, "w"), indent=2)
print(f"saved {OUT}")
