import os
import shutil
import json

VAL_DIR = "val"
OUT_DIR = "val_sorted"
LABEL_FILE = "ILSVRC2012_validation_ground_truth.txt"
CLASS_INDEX_FILE = "imagenet_class_index.txt"

# Load class index mapping: index -> WNID
with open(CLASS_INDEX_FILE, "r") as f:
    class_index = json.load(f)

idx_to_wnid = {int(v[0]): k for k, v in class_index.items()}

# Load validation labels
with open(LABEL_FILE, "r") as f:
    labels = [int(line.strip()) for line in f.readlines()]

assert len(labels) == 50000, "Label count mismatch!"

# Sort images
for i, label in enumerate(labels):
    wnid = idx_to_wnid[label]
    src = os.path.join(VAL_DIR, f"ILSVRC2012_val_{i+1:08d}.JPEG")
    dst_dir = os.path.join(OUT_DIR, wnid)
    os.makedirs(dst_dir, exist_ok=True)
    shutil.move(src, os.path.join(dst_dir, os.path.basename(src)))

print("ImageNet validation set successfully sorted.")
