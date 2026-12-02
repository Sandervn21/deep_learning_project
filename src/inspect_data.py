from collections import Counter
from pathlib import Path

from PIL import Image

RAW = Path("data/kaggle/raw")
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

all_files = [p for p in RAW.rglob("*") if p.is_file()]
print("File extensions found:", dict(Counter(p.suffix.lower() for p in all_files)))

files = sorted(p for p in all_files if p.suffix.lower() in IMG_EXTS)
print(f"\nTotal image files: {len(files)}")

print("\nImages per folder:")
folders = Counter(str(p.parent.relative_to(RAW)) for p in files)
for folder, n in sorted(folders.items()):
    print(f"  {n:6d}  {folder}")

print("\nFirst 5 file names:")
for p in files[:5]:
    print("  ", p.relative_to(RAW))

# Check sizes and modes on a sample of about 2000 images, to keep it fast
step = max(1, len(files) // 2000)
sizes, modes = Counter(), Counter()
for p in files[::step]:
    with Image.open(p) as im:
        sizes[im.size] += 1
        modes[im.mode] += 1

print(f"\nSizes (sample of {sum(sizes.values())}):", dict(sizes))
print("Modes:", dict(modes))
