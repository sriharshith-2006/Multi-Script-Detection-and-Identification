import os
import numpy as np
from pathlib import Path
from PIL import Image
import torch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ---------------- CONFIG (match your other scripts) ----------------
IMAGE_DIR = "DATASET/clean_dataset/Images"
ANNOT_DIR = "DATASET/clean_dataset/ANNOTATIONS"
TEST_INDICES_PATH = "saved_models/test_indices (2).pt"
MODEL_PATH = "saved_models/best_model (3).pth"  # only needed to read transform config, not to run inference

CLASS_NAMES = {
    1: "Latin/English",
    2: "Telugu",
    3: "Hindi",
    4: "Bangla"
}
label_map = {
    "Latin": 1, "English": 1, "Telugu": 2, "Hindi": 3, "Bangla": 4
}

# FPN feature map strides used by this model's anchor levels (P2-P6 style),
# matching the 5 anchor size groups in model.py: (8,16,32,64,128)
FPN_STRIDES = [4, 8, 16, 32, 64]

device = torch.device("cpu")  # no need for GPU, we only read config + do arithmetic

# ---------------- READ ACTUAL RESIZE CONFIG FROM THE MODEL ----------------
from model import get_model
model = get_model(num_classes=5)
# weights not needed for this check, but load if available for completeness
if os.path.exists(MODEL_PATH):
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    except Exception as e:
        print(f"(note: could not load weights, continuing with architecture only: {e})")
model.eval()

min_size = model.transform.min_size
max_size = model.transform.max_size
print("=" * 90)
print("MODEL'S INTERNAL RESIZE CONFIG (torchvision GeneralizedRCNNTransform)")
print("=" * 90)
print(f"min_size (target shorter side): {min_size}")
print(f"max_size (cap on longer side)  : {max_size}")

# use the smallest configured min_size if it's a tuple/list (eval-time typically uses one value)
target_min = min(min_size) if isinstance(min_size, (list, tuple)) else min_size


def resize_scale(orig_w, orig_h, target_min, target_max):
    """Mirrors torchvision's GeneralizedRCNNTransform.resize scale logic."""
    min_orig = float(min(orig_w, orig_h))
    max_orig = float(max(orig_w, orig_h))
    scale = target_min / min_orig
    if max_orig * scale > target_max:
        scale = target_max / max_orig
    return scale


# ---------------- FILE LISTING (same logic as dataset.py) ----------------
image_dir = Path(IMAGE_DIR)
annotation_dir = Path(ANNOT_DIR)
all_image_files = sorted(image_dir.glob("*"))
total = len(all_image_files)

if os.path.exists(TEST_INDICES_PATH):
    test_indices = set(torch.load(TEST_INDICES_PATH))
else:
    import random
    random.seed(42)
    indices = list(range(total))
    random.shuffle(indices)
    split = int(0.85 * total)
    test_indices = set(indices[split:])

print(f"\nAnalyzing {len(test_indices)} test images...\n")

# ---------------- COMPUTE POST-RESIZE BOX SIZES ----------------
post_resize_stats = {c: {"w": [], "h": [], "area": []} for c in CLASS_NAMES}
scales_used = []

for i in test_indices:
    image_path = all_image_files[i]
    annotation_path = annotation_dir / f"{image_path.stem}.txt"
    if not annotation_path.exists():
        continue

    try:
        with Image.open(image_path) as im:
            orig_w, orig_h = im.size
    except Exception:
        continue

    scale = resize_scale(orig_w, orig_h, target_min, max_size)
    scales_used.append(scale)

    with open(annotation_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 10:
            continue
        try:
            x_coords = list(map(int, parts[1:9:2]))
            y_coords = list(map(int, parts[2:9:2]))
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            if x_max <= x_min or y_max <= y_min:
                continue

            language = parts[9].strip()
            if language == "English":
                language = "Latin"
            if language not in label_map:
                continue
            cls_id = label_map[language]

            w = (x_max - x_min) * scale
            h = (y_max - y_min) * scale
            post_resize_stats[cls_id]["w"].append(w)
            post_resize_stats[cls_id]["h"].append(h)
            post_resize_stats[cls_id]["area"].append(w * h)
        except Exception:
            continue

print(f"Avg resize scale applied: {np.mean(scales_used):.3f} "
      f"(min={np.min(scales_used):.3f}, max={np.max(scales_used):.3f})\n")

# ---------------- REPORT: POST-RESIZE BOX SIZE PER CLASS ----------------
print("=" * 90)
print("POST-RESIZE BOX SIZE (what the backbone actually sees, after model.transform)")
print("=" * 90)
print(f"{'Class':<15}{'AvgW':>8}{'AvgH':>8}{'MedW':>8}{'MedH':>8}{'AvgArea':>10}{'%W<8px':>9}{'%H<8px':>9}")
print("-" * 75)
for c in CLASS_NAMES:
    ws = np.array(post_resize_stats[c]["w"])
    hs = np.array(post_resize_stats[c]["h"])
    areas = np.array(post_resize_stats[c]["area"])
    if len(ws) == 0:
        continue
    pct_w_tiny = 100.0 * np.mean(ws < 8)
    pct_h_tiny = 100.0 * np.mean(hs < 8)
    print(f"{CLASS_NAMES[c]:<15}{np.mean(ws):>8.1f}{np.mean(hs):>8.1f}{np.median(ws):>8.1f}"
          f"{np.median(hs):>8.1f}{np.mean(areas):>10.0f}{pct_w_tiny:>8.1f}%{pct_h_tiny:>8.1f}%")

# ---------------- REPORT: HOW MANY FEATURE-MAP CELLS EACH BOX COVERS PER FPN LEVEL ----------------
print("\n" + "=" * 90)
print("FEATURE MAP RESOLUTION CHECK (post-resize box size / FPN stride)")
print("=" * 90)
print("A box covering <1 cell at the stride matching its anchor level means the backbone")
print("has almost no spatial signal left to detect/localize it accurately.\n")

for c in CLASS_NAMES:
    ws = np.array(post_resize_stats[c]["w"])
    hs = np.array(post_resize_stats[c]["h"])
    if len(ws) == 0:
        continue
    print(f"{CLASS_NAMES[c]}:")
    for stride in FPN_STRIDES:
        cells_w = np.median(ws) / stride
        cells_h = np.median(hs) / stride
        print(f"   stride {stride:>3}: median box = {cells_w:.2f} x {cells_h:.2f} feature cells")
    print()

print("Done.")