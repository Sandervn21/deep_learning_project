import numpy as np, hashlib

d = np.load("data/processed/mstar_kaggle.npz")
X, y, split, names, nums = d["X"], d["y"], d["split"], d["names"], d["numbers"]
classes = [str(c) for c in d["classes"]]
S = ["train", "val", "test"]

# a) every file appears exactly once
print("duplicate file names:", len(names) - len(set(names)))

# b) no file or (class, number) pair shared between splits
for i, a in enumerate(S):
    for b in S[i + 1:]:
        na = {(int(c), int(n)) for c, n in zip(y[split == a], nums[split == a])}
        nb = {(int(c), int(n)) for c, n in zip(y[split == b], nums[split == b])}
        print(f"{a}&{b} shared (class, number):", len(na & nb))

# c) identical pixel arrays across splits
h = {s: {hashlib.md5(x.tobytes()).hexdigest() for x in X[split == s]} for s in S}
for i, a in enumerate(S):
    for b in S[i + 1:]:
        print(f"{a}&{b} identical images:", len(h[a] & h[b]))

# d) near-duplicates: correlation of each val/test image with its closest train image
def prep(x):                                   # 128x128 -> 32x32, zero-mean, unit-norm
    x = x.astype("float32").reshape(len(x), 32, 4, 32, 4).mean((2, 4)).reshape(len(x), -1)
    x -= x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

tr = prep(X[split == "train"])
for s in ["val", "test"]:
    q = prep(X[split == s])
    best = (q @ tr.T).max(1)
    print(f"{s}: max correlation with a train image | median {np.median(best):.3f} | "
          f"95th pct {np.percentile(best, 95):.3f} | max {best.max():.4f} | "
          f">0.999: {(best > 0.999).sum()}")