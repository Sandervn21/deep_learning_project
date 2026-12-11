import re, hashlib
from pathlib import Path
from collections import Counter, defaultdict

root = Path("data/kaggle/raw/Padded_imgs")
files = sorted(p for p in root.rglob("*") if p.is_file())

# 1. Files with "copy" in the name
copies = [p for p in files if "copy" in p.stem.lower()]
print("Files with 'copy' in name:", len(copies))
print(Counter(p.parent.name for p in copies))

# 2. Byte-identical files (same content)
by_hash = defaultdict(list)
for p in files:
    by_hash[hashlib.md5(p.read_bytes()).hexdigest()].append(p)
dups = [ps for ps in by_hash.values() if len(ps) > 1]
print("\nGroups of identical files:", len(dups))
print("Extra files that are exact duplicates:", sum(len(ps) - 1 for ps in dups))
cross = [ps for ps in dups if len({p.parent.name for p in ps}) > 1]
print("Identical groups spanning more than one class:", len(cross))
for ps in dups[:5]:
    print([str(p.relative_to(root)) for p in ps])

# 3. Number range per class
for cls in sorted({p.parent.name for p in files}):
    nums = sorted({int(re.search(r"\d+", p.stem).group())
                   for p in files if p.parent.name == cls})
    print(f"{cls}: {len(nums)} unique numbers, min {nums[0]}, max {nums[-1]}")


    import hashlib
from pathlib import Path

def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()

def list_unique_files(root):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    originals = [p for p in files if "copy" not in p.stem.lower()]
    copies = [p for p in files if "copy" in p.stem.lower()]

    kept = {(p.parent.name, md5(p)) for p in originals}
    if len(kept) != len(originals):
        raise ValueError("Some originals are identical to each other")
    for p in copies:
        if (p.parent.name, md5(p)) not in kept:
            raise ValueError(f"Copy without matching original: {p}")
    return originals

unique = list_unique_files(Path("data/kaggle/raw/Padded_imgs"))
print("Unique images:", len(unique))   # expected: 7419