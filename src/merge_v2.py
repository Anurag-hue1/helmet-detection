import os, random, shutil
from collections import defaultdict

random.seed(42)
SOURCES = [
    ("data_raw/with/train", 0, "h", False),      # helmet
    ("data_raw/without/train", 1, "n", True),    # non-helmet, keep 1 copy per photo
]
OUT = "data_v2"
if os.path.exists(OUT):
    raise SystemExit("data_v2 already exists, delete it first.")

assign = {}  # (prefix, group) -> split
groups_all = {}
for src, cls, pre, one_copy in SOURCES:
    groups = defaultdict(list)
    for f in sorted(os.listdir(f"{src}/images")):
        groups[f.split(".rf.")[0]].append(f)
    keys = sorted(groups)
    random.shuffle(keys)
    n = len(keys)
    nv, nt = int(n * 0.10), int(n * 0.10)
    for i, k in enumerate(keys):
        assign[(pre, k)] = "valid" if i < nv else "test" if i < nv + nt else "train"
    groups_all[pre] = (src, cls, groups, one_copy)
    print(pre, "source photos:", n, "| files:", sum(len(v) for v in groups.values()))

for pre, (src, cls, groups, one_copy) in groups_all.items():
    for k, files in groups.items():
        split = assign[(pre, k)]
        if one_copy:
            files = files[:1]
        os.makedirs(f"{OUT}/{split}/images", exist_ok=True)
        os.makedirs(f"{OUT}/{split}/labels", exist_ok=True)
        for f in files:
            stem = os.path.splitext(f)[0]
            lbl = f"{src}/labels/{stem}.txt"
            if not os.path.exists(lbl):
                continue
            lines = [l.split() for l in open(lbl).read().strip().splitlines() if l.strip()]
            new = "\n".join(" ".join([str(cls)] + p[1:]) for p in lines)
            shutil.copy(f"{src}/images/{f}", f"{OUT}/{split}/images/{pre}_{f}")
            open(f"{OUT}/{split}/labels/{pre}_{stem}.txt", "w").write(new)

open(f"{OUT}/data.yaml", "w").write(
    "train: train/images\nval: valid/images\ntest: test/images\n\n"
    "nc: 2\nnames: ['helmet', 'non-helmet']\n")
print("Done.")