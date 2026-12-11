from pathlib import Path
from collections import Counter
from PIL import Image

ROOT = Path("data/kaggle/raw/Padded_imgs")
EXT = {".png", ".jpg", ".jpeg", ".tif"}
files = [p for p in ROOT.rglob("*") if p.suffix.lower() in EXT]

print("total images:", len(files))
# total images = 9466
print("per class:", dict(sorted(Counter(p.parent.name for p in files).items())))
# per class = {2S1': 1164, 'BRDM_2': 1415, 'BTR_60': 1353, 'D7': 573, 'SLICY': 1270, 'T62': 1144, 'ZIL131': 1146, 'ZSU_23_4': 1401}
print("sizes:", Counter(Image.open(p).size for p in files))
#  Sizes: Counter({(368, 368): 9466})
print("example names:", [p.name for p in files[:5]])
example names: ['HB03906 (copy).JPG', 'HB03931 (copy).JPG', 'HB03893.JPG', 'HB03358 (another copy).JPG', 'HB03887.JPG']