"""Evaluate one trained ResNet-18 on original and masked AFRL test images.

Usage (from the repository root):
    python src/evaluate_mask_conditions.py --model models/resnet18_pre_up1_s0.keras

The model is never retrained. Normalisation uses the ORIGINAL training split
(raw 128x128 chips), exactly as in the training script.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import keras_hub  # noqa: F401  (registers ResNetBackbone so load_model works)
from tensorflow import keras

CROP = 88
START = (128 - CROP) // 2
CONDITIONS = {                      # condition name -> file suffix
    "original": "",
    "background_only": "_bg",
    "vehicle_plus_shadow_only": "_veh",
    "control": "_ctrl",
}


def metrics(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(0), 1)
    recall = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            str(i): {"precision": float(precision[i]), "recall": float(recall[i]),
                     "f1": float(f1[i]), "support": int(cm[i].sum())}
            for i in range(n_classes)
        },
        "confusion_matrix": cm.tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--original", default="data/processed/mstar_afrl.npz")
    p.add_argument("--model", default="models/resnet18_pre_up1_s0.keras")
    p.add_argument("--out", default=None)
    p.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args()

    original, model_path = Path(args.original), Path(args.model)
    out_path = Path(args.out or f"results/{model_path.stem}_mask_conditions.json")

    # original data: labels, split, and normalisation from the training split
    d = np.load(original, allow_pickle=False)
    X, y, split = d["X"], d["y"].astype(np.int64), d["split"].astype(str)
    classes = [str(c) for c in d["classes"]]
    test = split == "test"
    y_test = y[test]
    train_x = X[split == "train"].astype(np.float32)
    mean, std = float(train_x.mean()), float(train_x.std())
    del train_x
    print(f"Test images: {test.sum()} | mean={mean:.5g}, std={std:.5g}")

    model = keras.models.load_model(model_path, compile=False)

    results = {}
    for condition, suffix in CONDITIONS.items():
        path = original.with_name(f"{original.stem}{suffix}.npz")
        if suffix:
            v = np.load(path, allow_pickle=False)
            # masked file must be row-aligned with the original
            assert np.array_equal(v["y"], y) and np.array_equal(v["split"].astype(str), split), \
                f"{path.name} is not row-aligned with the original"
            X_cond = v["X"]
        else:
            X_cond = X

        # centre-crop, normalise, add channel axis
        x = X_cond[test, START:START + CROP, START:START + CROP].astype(np.float32)
        x = ((x - mean) / std)[..., None]

        y_pred = model.predict(x, batch_size=args.batch_size, verbose=0).argmax(1)
        results[condition] = metrics(y_test, y_pred, len(classes))
        print(f"{condition}: accuracy={results[condition]['accuracy']:.4f}, "
              f"macro-F1={results[condition]['macro_f1']:.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump({
            "model": str(model_path),
            "original_data": str(original),
            "test_split": "test (15-degree AFRL SOC)",
            "n_test": int(test.sum()),
            "classes": classes,
            "normalization": {"mean": mean, "std": std},
            "conditions": results,
        }, f, indent=2)
    print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    main()