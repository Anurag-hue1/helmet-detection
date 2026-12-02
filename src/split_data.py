import os, random, shutil
from collections import defaultdict

random.seed(42)
base = "data"
img_dir = f"{base}/train/images"
lbl_dir = f"{base}/train/labels"

if os.path.exists(f"{base}/valid"):
    raise SystemExit("valid/ already exists, split already done.")

# Roboflow names augmented copies like: name_jpg.rf.<hash>.jpg
groups = defaultdict(list)
for f in os.listdir(img_dir):
    groups[f.split(".rf.")[0]].append(f)

keys = sorted(groups)
random.shuffle(keys)
n = len(keys)
n_val, n_test = int(n * 0.10), int(n * 0.10)
print("source images (groups):", n, "| total files:", sum(len(v) for v in groups.values()))

assign = {}
for k in keys[:n_val]:
    assign[k] = "valid"
for k in keys[n_val:n_val + n_test]:
    assign[k] = "test"

for k, files in groups.items():
    split = assign.get(k)
    if split is None:
        continue
    os.makedirs(f"{base}/{split}/images", exist_ok=True)
    os.makedirs(f"{base}/{split}/labels", exist_ok=True)
    for f in files:
        stem = os.path.splitext(f)[0]
        shutil.move(f"{img_dir}/{f}", f"{base}/{split}/images/{f}")
        lbl = f"{lbl_dir}/{stem}.txt"
        if os.path.exists(lbl):
            shutil.move(lbl, f"{base}/{split}/labels/{stem}.txt")

print("Done. Run check_data.py to verify.")