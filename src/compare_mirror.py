import re
from pathlib import Path

KAGGLE = Path("data/kaggle/raw/Padded_imgs")
MIRROR = Path("data/mirror/soc")

def numbers(folder):
    return {int(re.search(r"\d+", p.stem).group())
            for p in folder.iterdir()
            if p.suffix.lower() == ".jpg" and "copy" not in p.stem.lower()}

for c in sorted(d.name for d in KAGGLE.iterdir() if d.is_dir()):
    key = c.replace("_", "")            # BTR_60 -> BTR60
    if not (MIRROR / "train" / key).exists():
        print(c, "not in mirror")
        continue
    k = numbers(KAGGLE / c)
    tr, te = numbers(MIRROR / "train" / key), numbers(MIRROR / "test" / key)
    print(f"{c}: Kaggle {len(k)} | in 17° train {len(k & tr)}/{len(tr)} | "
          f"in 15° test {len(k & te)}/{len(te)} | in neither {len(k - tr - te)}")