"""Grad-CAM for the A-ConvNets on original, background-only and vehicle-only AFRL test images.

Method: Selvaraju et al. (2017), Grad-CAM. The gradients are computed with tf.GradientTape,
the usual Keras approach; written with help of Claude (Anthropic).

Run from the repository root:
    python src/gradcam_afrl.py --model models/aconvnet_afrl.keras

Outputs:
    results/<model name>_gradcam.png         one correctly classified test image per class, 3 conditions
    results/<model name>_gradcam_focus.json  per class: share of Grad-CAM weight inside the vehicle+shadow
                                             mask versus the share of the crop the mask covers
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

CROP = 88
LO = (128 - CROP) // 2
BATCH = 256
CONDITIONS = {"original": "", "background-only": "_bg", "vehicle-only": "_veh"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/aconvnet_afrl.keras")
    p.add_argument("--original", default="data/processed/mstar_afrl.npz")
    return p.parse_args()


def make_grad_model(model, target_layer):
    """Model returning the target conv features and the final class scores."""
    inp = tf.keras.Input(shape=(CROP, CROP, 1))
    x, feats = inp, None
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        x = layer(x)
        if layer is target_layer:
            feats = x
    if feats is None:
        raise ValueError("Could not find the selected convolution layer.")
    return tf.keras.Model(inp, [feats, x])


def gradcam_batch(grad_model, x):
    """Grad-CAM maps (B, CROP, CROP, scaled 0-1 per image) for the predicted class."""
    x = tf.convert_to_tensor(x, dtype=tf.float32)
    with tf.GradientTape() as tape:
        feats, scores = grad_model(x, training=False)
        pred = tf.argmax(scores, axis=1)
        score = tf.gather(scores, pred, batch_dims=1)
    grads = tape.gradient(score, feats)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * feats, axis=-1))
    cam = cam / (tf.reduce_max(cam, axis=(1, 2), keepdims=True) + 1e-8)
    cam = tf.image.resize(cam[..., tf.newaxis], (CROP, CROP), method="bilinear")[..., 0]
    return cam.numpy(), pred.numpy()


def run(grad_model, images):
    cams, preds = [], []
    for s in range(0, len(images), BATCH):
        c, p = gradcam_batch(grad_model, images[s:s + BATCH])
        cams.append(c)
        preds.append(p)
    return np.concatenate(cams), np.concatenate(preds)


def main():
    args = parse_args()
    orig_path, model_path = Path(args.original), Path(args.model)
    for p in (orig_path, model_path):
        if not p.exists():
            raise SystemExit(f"Not found: {p}")

    with np.load(orig_path) as d:
        X = d["X"]
        y = d["y"].astype(int)
        split = d["split"].astype(str)
        classes = [str(c) for c in d["classes"]]
    train, test = split == "train", split == "test"
    mean, std = float(X[train].mean()), float(X[train].std())
    y_test = y[test]

    masks_path = orig_path.parent / f"{orig_path.stem}_masks.npz"
    with np.load(masks_path) as m:
        mask = m["mask"][test][:, LO:LO + CROP, LO:LO + CROP]
        fallback = m["fallback"].astype(bool)[test]

    raw = {}
    for cond, suffix in CONDITIONS.items():
        if cond == "original":
            Xc = X[test]
        else:
            with np.load(orig_path.parent / f"{orig_path.stem}{suffix}.npz") as v:
                Xc = v["X"][test]
        raw[cond] = Xc[:, LO:LO + CROP, LO:LO + CROP].astype(np.float32)

    model = tf.keras.models.load_model(model_path, compile=False)
    target = next(l for l in model.layers
                  if isinstance(l, tf.keras.layers.Conv2D) and l.filters == 64)
    grad_model = make_grad_model(model, target)

    cam, pred = {}, {}
    for cond, r in raw.items():
        cam[cond], pred[cond] = run(grad_model, ((r - mean) / std)[..., np.newaxis])

    # ---- how much of the heat is on the vehicle + shadow? (original images, correct predictions)
    ok = (pred["original"] == y_test) & ~fallback
    area = mask.mean(axis=(1, 2))
    inside = (cam["original"] * mask).sum((1, 2)) / (cam["original"].sum((1, 2)) + 1e-8)
    focus = {}
    print(f"{'class':8s} {'n':>4s} {'mask area share':>16s} {'Grad-CAM share in mask':>23s} {'ratio':>6s}")
    for k, c in enumerate(classes):
        sel = ok & (y_test == k)
        if not sel.any():
            continue
        a, h = float(area[sel].mean()), float(inside[sel].mean())
        focus[c] = {"n": int(sel.sum()), "mask_area_share": a,
                    "gradcam_share_in_mask": h, "ratio": h / a}
        print(f"{c:8s} {sel.sum():4d} {a:16.3f} {h:23.3f} {h / a:6.2f}")
    print("ratio > 1: the heat is concentrated on the vehicle+shadow more than its area would predict")

    # ---- figure: first correctly classified image of each class, three conditions
    picks = [int(np.where(ok & (y_test == k))[0][0]) for k in range(len(classes))
             if (ok & (y_test == k)).any()]
    fig, ax = plt.subplots(5, 6, figsize=(14, 12))
    for a in ax.ravel():
        a.axis("off")
    for n, i in enumerate(picks[:10]):
        r, c0 = n // 2, 3 * (n % 2)
        base = np.log10(raw["original"][i] + 1e-3)
        vmin, vmax = np.percentile(base, [1, 99.8])
        for j, cond in enumerate(CONDITIONS):
            a = ax[r, c0 + j]
            a.imshow(np.log10(raw[cond][i] + 1e-3), cmap="gray", vmin=vmin, vmax=vmax)
            a.imshow(cam[cond][i], cmap="jet", alpha=0.4, vmin=0, vmax=1)
            a.set_title(f"{classes[y_test[i]]} | {cond}\npredicted {classes[pred[cond][i]]}", fontsize=8)
            a.axis("off")
    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    png = Path("results") / f"{model_path.stem}_gradcam.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    out = Path("results") / f"{model_path.stem}_gradcam_focus.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump({"model": str(model_path), "n_test": int(len(y_test)),
                   "n_used": int(ok.sum()), "per_class": focus,
                   "note": ("Correctly classified original test images without fallback masks. "
                            "Grad-CAM map is 14x14 upsampled to 88x88, explained class = predicted class.")},
                  f, indent=2)
    print(f"Saved {png} and {out}")


if __name__ == "__main__":
    main()