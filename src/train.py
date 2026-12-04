import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

# ---- settings ----
CROP = 88          # Chen et al.: 88x88 crops from the 128x128 images
REPEAT = 10        # each training image is used 10 times per epoch, with different crops
BATCH = 100
WEIGHT_DECAY = 0.004
MOMENTUM = 0.9

p = argparse.ArgumentParser()
p.add_argument("--classes", type=int, choices=[7, 8], default=7)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--patience", type=int, default=15)
p.add_argument("--lr", type=float, default=0.01)
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
tag = f"acn_{args.classes}c_seed{args.seed}"
print("device:", device, "| run:", tag)

# ---- data ----
d = np.load("data/processed/mstar_kaggle.npz")
X, y_all, split, classes = d["X"], d["y"], d["split"], [str(c) for c in d["classes"]]
keep = [c for c in classes if args.classes == 8 or c != "SLICY"]
new_id = {classes.index(c): i for i, c in enumerate(keep)}
y_all = np.array([new_id.get(int(v), -1) for v in y_all])

def get(s):
    m = (split == s) & (y_all >= 0)
    x = torch.tensor(X[m], dtype=torch.float32).div(255).unsqueeze(1)
    return x, torch.tensor(y_all[m])

xtr, ytr = get("train")
xva, yva = get("val")
xte, yte = get("test")
mean, std = xtr.mean(), xtr.std()
xtr, xva, xte = [((x - mean) / std).to(device) for x in (xtr, xva, xte)]
ytr = ytr.to(device)
print("classes:", keep)
print("train / val / test:", len(xtr), len(xva), len(xte))

lo = (128 - CROP) // 2
def centre(x):
    return x[:, :, lo:lo + CROP, lo:lo + CROP]

def random_crops(x):
    off = torch.randint(0, 128 - CROP + 1, (x.shape[0], 2)).tolist()
    return torch.stack([xi[:, a:a + CROP, b:b + CROP] for xi, (a, b) in zip(x, off)])

# ---- model: A-ConvNets ----
class AConvNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5), nn.ReLU(), nn.MaxPool2d(2),     # 88 -> 84 -> 42
            nn.Conv2d(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2),    # 42 -> 38 -> 19
            nn.Conv2d(32, 64, 6), nn.ReLU(), nn.MaxPool2d(2),    # 19 -> 14 -> 7
            nn.Conv2d(64, 128, 5), nn.ReLU(), nn.Dropout(0.5),   # 7 -> 3
            nn.Conv2d(128, n_classes, 3),                        # 3 -> 1
            nn.Flatten())
    def forward(self, x):
        return self.net(x)

model = AConvNet(len(keep)).to(device)
opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=MOMENTUM,
                      weight_decay=WEIGHT_DECAY)
loss_fn = nn.CrossEntropyLoss()

@torch.no_grad()
def predict(x):
    model.eval()
    out = [model(centre(x[i:i + 500])).argmax(1) for i in range(0, len(x), 500)]
    return torch.cat(out).cpu().numpy()

def metrics(y_true, y_pred, k):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return cm, prec, rec, f1

# ---- training with early stopping on validation accuracy ----
best_acc, best_epoch, best_state, wait = -1, 0, None, 0
t0 = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    idx = torch.arange(len(xtr), device=device).repeat(REPEAT)
    idx = idx[torch.randperm(len(idx), device=device)]
    total = 0.0
    for i in range(0, len(idx), BATCH):
        b = idx[i:i + BATCH]
        loss = loss_fn(model(random_crops(xtr[b])), ytr[b])
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * len(b)
    val_acc = float((predict(xva) == yva.numpy()).mean())
    print(f"epoch {epoch:3d} | train loss {total / len(idx):.4f} | val acc {val_acc:.4f}")
    if val_acc > best_acc:
        best_acc, best_epoch, wait = val_acc, epoch, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        wait += 1
        if wait >= args.patience:
            print("early stopping")
            break

model.load_state_dict(best_state)
print(f"best epoch {best_epoch} | val acc {best_acc:.4f} | {time.time() - t0:.0f} s")

# ---- test (15 degrees) ----
pred, true = predict(xte), yte.numpy()
k = len(keep)
cm, prec, rec, f1 = metrics(true, pred, k)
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

Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
json.dump(res, open(f"results/{tag}.json", "w"), indent=2)
torch.save({"state": best_state, "mean": mean.item(), "std": std.item(), "classes": keep},
           f"models/{tag}.pt")
print("saved results/" + tag + ".json and models/" + tag + ".pt")