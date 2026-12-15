"""Train an A-ConvNet on one AFRL masked dataset and evaluate its test split.

Default: background-only training/testing.
Run from the repository root:
    python src/train_masked_model.py

To train the symmetric vehicle-plus-shadow-only model:
    python src/train_masked_model.py \
        --data data/processed/mstar_afrl_veh.npz \
        --run-name aconvnet_afrl_veh

This reproduces the architecture and main training settings in model_new.py.
Normalization is computed using this dataset's TRAIN split only and saved in a
sidecar JSON, so the correct values can be used for later inference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, initializers


CROP = 88
CROP_START = (128 - CROP) // 2
BATCH = 100
LR = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 0.004
EPOCHS = 30
PATIENCE = 15
REPEAT = 10


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/mstar_afrl_bg.npz",
                        help="masked AFRL NPZ; default is background-only")
    parser.add_argument("--run-name", default="aconvnet_afrl_bg",
                        help="prefix for saved model and result files")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--repeat", type=int, default=REPEAT,
                        help="training-dataset repetitions per epoch, as in model_new.py")
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--learning-rate", type=float, default=LR)
    parser.add_argument("--momentum", type=float, default=MOMENTUM)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    return parser.parse_args()


def build_aconvnet(n_classes, weight_decay):
    """Same all-convolutional architecture as model_new.py."""
    def conv(filters, size, bias=0.1, **kwargs):
        return layers.Conv2D(
            filters,
            size,
            kernel_initializer=initializers.RandomNormal(stddev=0.01),
            bias_initializer=initializers.Constant(bias),
            kernel_regularizer=regularizers.l2(weight_decay / 2),
            **kwargs,
        )

    return keras.Sequential([
        keras.Input((CROP, CROP, 1)),
        conv(16, 5, activation="relu"), layers.MaxPooling2D(2),
        conv(32, 5, activation="relu"), layers.MaxPooling2D(2),
        conv(64, 6, activation="relu"), layers.MaxPooling2D(2),
        conv(128, 5, activation="relu"), layers.Dropout(0.5),
        conv(n_classes, 3, bias=0.0),
        layers.Flatten(),
    ])


def centre_crop(images):
    return images[:, CROP_START:CROP_START + CROP,
                  CROP_START:CROP_START + CROP, :]


def score_predictions(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "test_accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "test_macro_f1": float(f1.mean()),
        "per_class": {
            str(i): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(cm[i].sum()),
            }
            for i in range(n_classes)
        },
        "confusion_matrix": cm.tolist(),
    }


def main():
    args = parse_args()
    if args.epochs < 1 or args.patience < 1 or args.repeat < 1 or args.batch_size < 1:
        raise SystemExit("epochs, patience, repeat, and batch-size must be positive")

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Data file not found: {data_path}. Run src/make_masks.py first.")

    keras.utils.set_random_seed(args.seed)
    with np.load(data_path, allow_pickle=False) as d:
        required = {"X", "y", "split", "classes", "names"}
        missing = required.difference(d.files)
        if missing:
            raise SystemExit(f"Dataset is missing keys: {sorted(missing)}")
        X = d["X"].astype(np.float32)[..., np.newaxis]
        y = d["y"].astype(np.int64)
        split = d["split"].astype(str)
        classes = [str(c) for c in d["classes"].tolist()]
        names = d["names"].astype(str)

    if len(X) != len(y) or len(X) != len(split) or len(X) != len(names):
        raise SystemExit("X, y, split, and names have inconsistent lengths.")
    if X.ndim != 4 or X.shape[1:] != (128, 128, 1):
        raise SystemExit(f"Expected X shape (N,128,128,1); got {X.shape}")

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"
    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise SystemExit("Dataset must contain non-empty train, val, and test splits.")
    if y.min() < 0 or y.max() >= len(classes):
        raise SystemExit("Labels do not match the class list.")

    x_train = X[train_mask]
    y_train = y[train_mask]
    x_val = centre_crop(X[val_mask])
    y_val = y[val_mask]
    x_test = centre_crop(X[test_mask])
    y_test = y[test_mask]

    # Match model_new.py: calculate scalar normalisation from raw TRAIN images
    # before cropping, then apply those same values to every split.
    mean = float(x_train.mean())
    std = float(x_train.std())
    if not np.isfinite(std) or std == 0:
        raise SystemExit(f"Invalid training standard deviation: {std}")
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    def random_crop(image, label):
        return tf.image.random_crop(image, (CROP, CROP, 1)), label

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(len(x_train), seed=args.seed, reshuffle_each_iteration=True)
        .map(random_crop)
        .batch(args.batch_size)
        .repeat(args.repeat)
    )

    model = build_aconvnet(len(classes), args.weight_decay)
    model.compile(
        optimizer=keras.optimizers.SGD(
            learning_rate=args.learning_rate, momentum=args.momentum
        ),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    stop = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=args.patience, restore_best_weights=True
    )

    print(f"Dataset: {data_path}")
    print(f"Run name: {args.run_name}")
    print(f"Train/val/test: {len(y_train)}/{len(y_val)}/{len(y_test)}")
    print(f"Classes: {classes}")
    print(f"Train normalisation: mean={mean:.7g}, std={std:.7g}")

    history = model.fit(
        train_ds,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        callbacks=[stop],
        verbose=1,
    )

    logits = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    y_pred = np.argmax(logits, axis=1).astype(np.int64)
    scores = score_predictions(y_test, y_pred, len(classes))
    print(
        f"\nTest accuracy: {scores['test_accuracy']:.4f}; "
        f"macro-F1: {scores['test_macro_f1']:.4f}"
    )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(np.asarray(scores["confusion_matrix"]))

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    model_path = Path("models") / f"{args.run_name}.keras"
    prep_path = Path("models") / f"{args.run_name}_preprocessing.json"
    result_path = Path("results") / f"{args.run_name}.json"
    model.save(model_path)

    preprocessing = {
        "data": str(data_path),
        "classes": classes,
        "input_shape": [CROP, CROP, 1],
        "crop": CROP,
        "normalization_mean": mean,
        "normalization_std": std,
        "normalization_source": "training split only, raw 128x128 images",
    }
    with prep_path.open("w", encoding="utf-8") as f:
        json.dump(preprocessing, f, indent=2)

    result = {
        "run_name": args.run_name,
        "dataset": str(data_path),
        "model": str(model_path),
        "preprocessing": str(prep_path),
        "condition": "background-only" if "_bg" in data_path.stem else data_path.stem,
        "test_split": "test (15-degree AFRL SOC)",
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "classes": classes,
        "seed": int(args.seed),
        "hyperparameters": {
            "epochs_max": int(args.epochs),
            "patience": int(args.patience),
            "repeat": int(args.repeat),
            "batch_size": int(args.batch_size),
            "learning_rate": float(args.learning_rate),
            "momentum": float(args.momentum),
            "weight_decay": float(args.weight_decay),
        },
        "normalization": preprocessing,
        **scores,
        "training_history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
    }
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved model: {model_path}")
    print(f"Saved preprocessing: {prep_path}")
    print(f"Saved test results: {result_path}")


if __name__ == "__main__":
    main()