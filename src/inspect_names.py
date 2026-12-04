import re
from pathlib import Path
from collections import Counter

root = Path("data/kaggle/raw/Padded_imgs")
files = sorted(p for p in root.rglob("*") if p.is_file())
print("Total files:", len(files))
print("Extensions:", Counter(p.suffix.lower() for p in files))

# Files the current regex cannot parse
bad = [p for p in files if re.match(r"(\D*)(\d+)", p.stem) is None]
print("\nUnmatched files:", len(bad))
for p in bad[:10]:
    print("  ", p.relative_to(root))

# Files with more than one number (ambiguous grouping)
multi = [p for p in files if len(re.findall(r"\d+", p.stem)) > 1]
print("\nFiles with several numbers:", len(multi))
for p in multi[:10]:
    print("  ", p.name)

# Sample names per class
for cls in sorted({p.parent.name for p in files}):
    names = [p.name for p in files if p.parent.name == cls]
    print(f"\n{cls}: {len(names)} files, e.g.", names[:3])