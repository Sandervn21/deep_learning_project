from pathlib import Path
from PIL import Image, ImageDraw

RAW = Path("data/kaggle/raw/Padded_imgs")
classes = sorted(d.name for d in RAW.iterdir() if d.is_dir())

def box(size, s):
    a = (size - s) // 2
    return [a, a, a + s - 1, a + s - 1]

tiles = []
for c in classes:
    p = sorted((RAW / c).iterdir())[0]       # try [100] or [-1] for other frames
    im = Image.open(p).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle(box(368, 253), outline="yellow", width=2)   # = Chen's 88/128 crop
    tiles.append(im)

montage = Image.new("RGB", (368 * 4, 368 * 2))
for i, t in enumerate(tiles):
    montage.paste(t, ((i % 4) * 368, (i // 4) * 368))
montage.save("data/kaggle/montage_crops.png")
print("Saved data/kaggle/montage_crops.png")