import numpy as np, tensorflow as tf

CROP, START = 88, (128 - 88) // 2
d = np.load("data/processed/mstar_afrl.npz", allow_pickle=False)
X, y = d["X"], d["y"].astype(int)
split = d["split"].astype(str)
az = d["azimuth"].astype(float) % 360

# normalisation from the ORIGINAL training split (same as model_new.py)
x_tr = X[split == "train"].astype(np.float32)
mean, std = float(x_tr.mean()), float(x_tr.std())

test = split == "test"
x = X[test].astype(np.float32)[:, START:START+CROP, START:START+CROP]
x = ((x - mean) / std)[..., None]

model = tf.keras.models.load_model("models/aconvnet_afrl.keras", compile=False)
pred = model.predict(x, batch_size=128, verbose=0).argmax(1)

bins = (az[test] // 45).astype(int)          # eight 45-degree sectors
for b in range(8):
    m = bins == b
    print(f"{b*45:3d}-{b*45+45:3d} deg  n={m.sum():4d}  "
          f"acc={(pred[m] == y[test][m]).mean():.3f}")