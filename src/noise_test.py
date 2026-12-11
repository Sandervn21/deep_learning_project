"""Noise robustness test for a trained A-ConvNets checkpoint.

Run after the training script has produced models/<tag>.pt, e.g.
    python noise_test.py --classes 8 --seed 0

Two corruptions are applied to the 15-degree TEST images only (the model is
never retrained on noise):
  1. additive white Gaussian noise at a given SNR (dB)
  2. multiplicative speckle with L looks (fewer looks = stronger speckle)
Noise is added to the raw [0, 1] amplitude image after the 88x88 centre crop,
and only then normalised with the training mean/std stored in the checkpoint.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

CROP = 88
SNRS_DB = [20, 10, 5, 0, -5]   # additive Gaussian noise levels
LOOKS = [8, 4, 2, 1]           # speckle levels (L looks)
REPS = 5                       # noise draws per level, to report mean +/- std

p = argparse.ArgumentParser()
p.add_argument("--classes", type=int, choices=[7, 8], default=7)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

tag = f"acn_{args.classes}c_seed{args.seed}"
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
rng = np.random.default_rng(1234)   # fixed noise seed -> comparable across runs

# ---- model (identical to the training script) ----
class AConvNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 6), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 5), nn.ReLU(), nn.Dropout(0.5),
            nn.Conv2d(128, n_classes, 3),
            nn.Flatten())
    def forward(self, x):
        return self.net(x)

ckpt = torch.load(f"models/{tag}.pt", map_location="cpu")
keep, mean, std = ckpt["classes"], ckpt["mean"], ckpt["std"]
model = AConvNet(len(keep)).to(device)
model.load_state_dict(ckpt["state"])
model.eval()

# ---- test data (same filtering as the training script) ----
d = np.load("data/processed/mstar_kaggle.npz")
X, y_all, split, classes = d["X"], d["y"], d["split"], [str(c) for c in d["classes"]]
new_id = {classes.index(c): i for i, c in enumerate(keep)}
y_all = np.array([new_id.get(int(v), -1) for v in y_all])
m = (split == "test") & (y_all >= 0)
x_raw = X[m].astype(np.float32) / 255.0            # (N, 128, 128) in [0, 1]
y_true = y_all[m]
lo = (128 - CROP) // 2
x_raw = x_raw[:, lo:lo + CROP, lo:lo + CROP]       # centre crop, as in training
print("run:", tag, "| device:", device, "| n_test:", len(y_true))

# ---- corruptions (numpy, on CPU) ----
def add_gaussian(x, snr_db):
    p_sig = (x ** 2).mean(axis=(1, 2), keepdims=True)       # per-image power
    sigma = np.sqrt(p_sig / (10 ** (snr_db / 10)))
    return x + rng.standard_normal(x.shape).astype(np.float32) * sigma

def add_speckle(x, looks):
    # intensity speckle ~ Gamma(L, 1/L) with mean 1; amplitude is its sqrt
    s = rng.gamma(looks, 1.0 / looks, size=x.shape).astype(np.float32)
    return x * np.sqrt(s)

@torch.no_grad()
def accuracy(x):
    xt = torch.tensor((x - mean) / std, dtype=torch.float32).unsqueeze(1)
    pred = []
    for i in range(0, len(xt), 500):
        pred.append(model(xt[i:i + 500].to(device)).argmax(1).cpu())
    return float((torch.cat(pred).numpy() == y_true).mean())

def sweep(fn, levels):
    out = {}
    for lv in levels:
        accs = [accuracy(fn(x_raw, lv)) for _ in range(REPS)]
        out[str(lv)] = {"mean": float(np.mean(accs)), "std": float(np.std(accs))}
        print(f"  level {lv:>4} | acc {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    return out

clean = accuracy(x_raw)
print(f"clean test accuracy: {clean:.4f}")
print("additive Gaussian noise (SNR in dB):")
gauss = sweep(add_gaussian, SNRS_DB)
print("multiplicative speckle (looks L):")
speckle = sweep(add_speckle, LOOKS)

Path("results").mkdir(exist_ok=True)
res = {"run": tag, "clean_acc": clean, "gaussian_snr_db": gauss,
       "speckle_looks": speckle, "reps": REPS}
json.dump(res, open(f"results/{tag}_noise.json", "w"), indent=2)
print("saved results/" + tag + "_noise.json")