import numpy as np
import matplotlib.pyplot as plt

d = np.load("data/processed/mstar_kaggle.npz")
X, y, split, classes = d["X"], d["y"], d["split"], d["classes"]
print(X.shape, X.dtype, X.min(), X.max())

fig, axes = plt.subplots(2, len(classes), figsize=(2 * len(classes), 4.4))
for j, c in enumerate(classes):
    for i, s in enumerate(["train", "test"]):
        idx = np.where((y == j) & (split == s))[0]
        ax = axes[i, j]
        if len(idx):
            ax.imshow(X[idx[0]][20:108, 20:108], cmap="gray")   # centre 88x88
        ax.axis("off")
        ax.set_title(f"{c}\n{s}" if i == 0 else s, fontsize=8)
plt.tight_layout()
plt.savefig("examples.png", dpi=150)