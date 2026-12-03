import os, sys

base = sys.argv[1] if len(sys.argv) > 1 else "data"
for split in sorted(os.listdir(base)):
    img_dir = os.path.join(base, split, "images")
    lbl_dir = os.path.join(base, split, "labels")
    if os.path.isdir(img_dir):
        imgs = {os.path.splitext(f)[0] for f in os.listdir(img_dir)}
        lbls = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir)}
        print(split, "->", "images:", len(imgs), "| labels:", len(lbls),
              "| images without label:", len(imgs - lbls))