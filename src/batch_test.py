import os, sys, cv2
from src.detect import detect, draw

src_dir = sys.argv[1] if len(sys.argv) > 1 else "test_photos"
out_dir = "results/batch_test"
os.makedirs(out_dir, exist_ok=True)

for name in sorted(os.listdir(src_dir)):
    img = cv2.imread(os.path.join(src_dir, name))
    if img is None:
        continue
    dets = detect(img, conf=0.4)
    summary = ", ".join(f'{d["class"]} {d["confidence"]}' for d in dets) or "nothing"
    print(f"{name}: {summary}")
    cv2.imwrite(os.path.join(out_dir, name), draw(img, dets))