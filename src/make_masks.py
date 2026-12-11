"""Make masked versions of the MSTAR images for the background twist.

Input : data/processed/mstar_afrl.npz   (made by prepare_afrl.py)
Output: data/processed/mstar_afrl_bg.npz    background only: vehicle + shadow removed
        data/processed/mstar_afrl_veh.npz   vehicle only: own background replaced
        data/processed/mstar_afrl_ctrl.npz  control: an equally large patch of ground removed
        data/processed/mstar_afrl_masks.npz the masks themselves (for checks and Grad-CAM)
        results/mask_examples.png           picture to check the masks by eye

Each output .npz has the same keys as mstar_afrl.npz (X, y, split, numbers,
classes, names, azimuth, depression, serial), so the training/testing scripts
can load it the same way: only the file name changes.

Run from the project folder:
    python src/make_masks.py

How it works (per image, all with numpy only):
1. MASK. On a log (dB) scale and slightly smoothed, the vehicle is much BRIGHTER than
   the ground and its radar shadow much DARKER. We take the bright blob nearest the
   centre plus the dark blobs touching it, fill holes and add a small margin.
   If that fails (blob too small or too large) we fall back to a central box.
2. FILL. Removed pixels are filled with 8x8 patches copied from the ground at the
   edge of the SAME image, so the result looks like ordinary ground, not a black hole
   (a black hole is something the network never saw in training).
   - background only: vehicle + shadow filled with the image's own ground
   - vehicle only:    everything outside the mask filled with ground from a random
                      OTHER image (any class), scaled to one common brightness level,
                      so the ground carries no class information
   - control:         random 8x8 squares of ground inside the 88x88 crop, together as
                      large as the vehicle mask, filled with the image's own ground
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/mstar_afrl.npz")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-plot", action="store_true", help="skip the example picture")
args = ap.parse_args()

SIZE = 128
CROP_LO, CROP_HI = 20, 108   # the centre 88x88 crop the network sees at test time
FRAME = 20                   # ground reference: pixels within 20 px of the image edge
SMOOTH = 5                   # box filter size for finding the bright vehicle
SMOOTH_DARK = 9              # larger box filter for the (larger, fainter) shadow
BRIGHT_K = 3.0               # vehicle: smoothed dB > ground median + 3 sd
DARK_K = 1.5               # shadow:  smoothed dB < ground median - 1.5 sd (of the 9x9-smoothed ground)
SHADOW_REACH = 12            # a dark blob counts as shadow if it lies within 12 px of the vehicle
MARGIN = 3                   # extra pixels added around the final mask
MIN_AREA, MAX_AREA = 150, 4500
FALLBACK = 56                # side of the central box used if the mask fails
P = 8                        # patch size for filling

rng = np.random.default_rng(args.seed)
d = np.load(args.data)
X = d["X"].astype(np.float32)
N = len(X)
print(f"loaded {args.data}: {X.shape}")


# ---------------------------------------------------------------------------
# small image tools (numpy only, so no extra packages are needed)
# ---------------------------------------------------------------------------
def box_mean(a, k):
    pad = k // 2
    ap_ = np.pad(a, pad, mode="edge")
    c = ap_.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def dilate(m, r):
    """Grow a mask by about r pixels, via a fast box sum. The square is made a bit
    smaller (0.886 r) so it covers the same area as a disk of radius r."""
    k = int(round(0.886 * r))
    if k <= 0:
        return m.copy()
    return box_mean(m.astype(np.float32), 2 * k + 1) > 1e-6


def erode(m, r):
    return ~dilate(~m, r)


def _grow1(a):
    """4-neighbour max of a boolean image (one step of growing)."""
    out = a.copy()
    out[1:] |= a[:-1]; out[:-1] |= a[1:]; out[:, 1:] |= a[:, :-1]; out[:, :-1] |= a[:, 1:]
    return out


def components(m):
    """Label 4-connected blobs. Returns a label image (0 = none) and the number of blobs.
    Every pixel repeatedly takes the smallest label among its neighbours until nothing changes."""
    big = m.size + 1
    lab = np.where(m, np.arange(1, m.size + 1).reshape(m.shape), big)
    while True:
        new = lab.copy()
        new[1:] = np.minimum(new[1:], lab[:-1]); new[:-1] = np.minimum(new[:-1], lab[1:])
        new[:, 1:] = np.minimum(new[:, 1:], lab[:, :-1]); new[:, :-1] = np.minimum(new[:, :-1], lab[:, 1:])
        new[~m] = big
        if np.array_equal(new, lab):
            break
        lab = new
    ids = np.unique(lab[m])
    out = np.zeros(m.shape, np.int32)
    out[m] = np.searchsorted(ids, lab[m]) + 1
    return out, len(ids)


def fill_holes(m):
    """Everything not reachable from the image edge through non-mask pixels is a hole."""
    edge = np.zeros_like(m)
    edge[0] = edge[-1] = True
    edge[:, 0] = edge[:, -1] = True
    outside = edge & ~m
    while True:
        new = _grow1(outside) & ~m
        if np.array_equal(new, outside):
            break
        outside = new
    return ~outside


frame = np.ones((SIZE, SIZE), bool)
frame[FRAME:SIZE - FRAME, FRAME:SIZE - FRAME] = False
centre_win = np.zeros((SIZE, SIZE), bool)
centre_win[CROP_LO:CROP_HI, CROP_LO:CROP_HI] = True
yy, xx = np.mgrid[:SIZE, :SIZE]
dist_c = np.hypot(yy - SIZE / 2, xx - SIZE / 2)
box = np.zeros((SIZE, SIZE), bool)
b0 = (SIZE - FALLBACK) // 2
box[b0:b0 + FALLBACK, b0:b0 + FALLBACK] = True


# ---------------------------------------------------------------------------
# 1. vehicle + shadow mask
# ---------------------------------------------------------------------------
def make_mask(img):
    db = 20 * np.log10(img + 1e-6)
    sm = box_mean(db, SMOOTH)
    med, sd = np.median(sm[frame]), sm[frame].std()
    bright = (sm > med + BRIGHT_K * sd) & centre_win
    sm9 = box_mean(db, SMOOTH_DARK)
    med9, sd9 = np.median(sm9[frame]), sm9[frame].std()
    dark = (sm9 < med9 - DARK_K * sd9) & centre_win

    lab, n = components(bright)
    if n == 0:
        return box.copy(), True
    # the bright blob closest to the centre is the vehicle; keep other large bright
    # blobs close to it (parts of the same vehicle)
    sizes = np.bincount(lab.ravel())[1:]
    mean_d = np.array([dist_c[lab == i + 1].mean() for i in range(n)])
    main = int(np.argmin(mean_d - 0.05 * sizes)) + 1
    target = lab == main
    near = dilate(target, 6)
    for i in range(1, n + 1):
        if i != main and sizes[i - 1] >= 10 and (near & (lab == i)).any():
            target |= lab == i
    # shadow: dark blobs that touch the (slightly grown) vehicle
    dl, dn = components(dark)
    near = dilate(target, SHADOW_REACH)
    shadow = np.zeros_like(target)
    for i in range(1, dn + 1):
        blob = dl == i
        if (blob & near).any():
            shadow |= blob
    # grow by 5 px and shrink by 3 px: bridges gaps of up to ~10 px between vehicle
    # parts and shadow (net growth 2 px), then fill any holes inside
    m = fill_holes(erode(dilate(target | shadow, 5), 3))
    m = dilate(m, MARGIN) & centre_win
    area = int(m.sum())
    if area < MIN_AREA or area > MAX_AREA:
        return box.copy(), True
    return m, False


# ---------------------------------------------------------------------------
# 2. filling with ground patches
# ---------------------------------------------------------------------------
def patch_bank(img, keep_out):
    """All 8x8 patches (stride 4) from the image edge that do not touch the mask."""
    ok = frame & ~dilate(keep_out, 2)
    bank = []
    for y in range(0, SIZE - P + 1, 4):
        for x in range(0, SIZE - P + 1, 4):
            if ok[y:y + P, x:x + P].all():
                bank.append(img[y:y + P, x:x + P])
    return np.array(bank)


def fill(img, region, bank):
    """Replace the pixels in `region` with random patches from `bank`."""
    out = img.copy()
    for y in range(0, SIZE, P):
        for x in range(0, SIZE, P):
            r = region[y:y + P, x:x + P]
            if r.any():
                patch = bank[rng.integers(len(bank))][:r.shape[0], :r.shape[1]]
                out[y:y + P, x:x + P][r] = patch[r]
    return out


def control_region(mask):
    """Random 8x8 squares of ground inside the 88x88 crop, about as large as the mask."""
    allowed = centre_win & ~dilate(mask, 2)
    want, got = int(mask.sum()), np.zeros_like(mask)
    cells = [(y, x) for y in range(CROP_LO, CROP_HI - P + 1, P)
             for x in range(CROP_LO, CROP_HI - P + 1, P)
             if allowed[y:y + P, x:x + P].all()]
    for k in rng.permutation(len(cells)):
        if got.sum() >= want:
            break
        y, x = cells[k]
        got[y:y + P, x:x + P] = True
    return got


# ---------------------------------------------------------------------------
# 3. run over all images
# ---------------------------------------------------------------------------
masks = np.zeros((N, SIZE, SIZE), bool)
ctrl = np.zeros((N, SIZE, SIZE), bool)
fallback = np.zeros(N, bool)
X_bg, X_veh, X_ctrl = X.copy(), X.copy(), X.copy()

for i in range(N):
    masks[i], fallback[i] = make_mask(X[i])
banks = [patch_bank(X[i], masks[i]) for i in range(N)]
# For "vehicle only", ground from another image is brought to the SAME brightness level
# for every image (the median ground level of the whole data set). Otherwise the
# brightness of the donor's ground would differ from image to image, and a pasted
# vehicle could stand out (or blend in) for reasons that have nothing to do with it.
ground_med = np.median([np.median(b) for b in banks])
veh_banks = [b * (ground_med / np.median(b)) for b in banks]
donors = rng.integers(0, N, size=N)
donors = np.where(donors == np.arange(N), (donors + 1) % N, donors)   # never itself

for i in range(N):
    X_bg[i] = fill(X[i], masks[i], banks[i])
    X_veh[i] = fill(X[i], ~masks[i], veh_banks[donors[i]])
    ctrl[i] = control_region(masks[i])
    X_ctrl[i] = fill(X[i], ctrl[i], banks[i])
    if (i + 1) % 1000 == 0:
        print(f"  {i + 1}/{N}")

# ---------------------------------------------------------------------------
# 4. checks and saving
# ---------------------------------------------------------------------------
area = masks.sum((1, 2))
ratio = ctrl.sum((1, 2)) / np.maximum(area, 1)
print(f"\nmask area (pixels): median {np.median(area):.0f}, 5-95% {np.percentile(area, 5):.0f}"
      f"-{np.percentile(area, 95):.0f} | fallback box used for {fallback.sum()} of {N} images")
print(f"control area / mask area: median {np.median(ratio):.2f} "
      f"(below 0.9 for {(ratio < 0.9).sum()} images: not enough free ground in the crop)")
classes = [str(c) for c in d["classes"]]
y = d["y"]
for k, c in enumerate(classes):
    sel = y == k
    print(f"  {c:7s} mask median {np.median(area[sel]):5.0f} px | fallback {fallback[sel].sum():3d}")

meta = {k: d[k] for k in d.files if k != "X"}
out_dir = Path(args.data).parent
stem = Path(args.data).stem
for tag, Xo in (("bg", X_bg), ("veh", X_veh), ("ctrl", X_ctrl)):
    np.savez(out_dir / f"{stem}_{tag}.npz", X=Xo, **meta)   # uncompressed: much faster to write
np.savez_compressed(out_dir / f"{stem}_masks.npz", mask=masks, control=ctrl,
                    fallback=fallback, donor=donors, names=d["names"])
print("saved", ", ".join(f"{stem}_{t}.npz" for t in ("bg", "veh", "ctrl", "masks")), "in", out_dir)

if not args.no_plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = lambda a: np.log10(a[CROP_LO:CROP_HI, CROP_LO:CROP_HI] + 1e-3)
    picks = [np.where(y == k)[0][0] for k in range(len(classes)) if (y == k).any()]
    cols = ["original", "mask", "background only", "vehicle only", "control"]
    fig, ax = plt.subplots(len(picks), 5, figsize=(10, 2 * len(picks)))
    for r, i in enumerate(picks):
        imgs = [show(X[i]), masks[i][CROP_LO:CROP_HI, CROP_LO:CROP_HI],
                show(X_bg[i]), show(X_veh[i]), show(X_ctrl[i])]
        vmin, vmax = np.percentile(imgs[0], [1, 99.8])
        for c, im in enumerate(imgs):
            a = ax[r, c]
            a.imshow(im, cmap="gray", **({} if c == 1 else dict(vmin=vmin, vmax=vmax)))
            a.set_xticks([]); a.set_yticks([])
            if r == 0: a.set_title(cols[c], fontsize=9)
            if c == 0: a.set_ylabel(classes[y[i]], fontsize=9)
    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/mask_examples.png", dpi=120)
    print("saved results/mask_examples.png (centre 88x88 crop, log scale)")
