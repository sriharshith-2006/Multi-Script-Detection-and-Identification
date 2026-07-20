"""
Confusion Matrix Evaluation for Script Detection Model
========================================================
Runs the trained detector over the held-out test split, matches predicted
boxes to ground-truth boxes via IoU, and builds a confusion matrix that
shows exactly which scripts get mistaken for which others (e.g. Hindi
predicted as Bangla), plus per-class precision/recall/F1.

Usage:
    python confusion_matrix_eval.py
"""

import os
import torch
import numpy as np
from model import get_model
from dataset import MyDataset, collate_fn

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ── Config (mirrors your inference script) ───────────────────────────
MODEL_PATH        = "saved_models/best_model(new).pth"
IMAGE_DIR         = "DATASET/final_dataset/Images"
ANNOT_DIR         = "DATASET/final_dataset/ANNOTATIONS"
TEST_INDICES_PATH = "saved_models/test_indices(new).pt"
OUTPUT_DIR        = "outputs"

SCORE_THRESH = 0.5   # same as your inference filtering
NMS_THRESH   = 0.2   # same as your inference config
IOU_MATCH_THRESH = 0.5   # IoU required to consider a pred/gt box "the same object"

CLASS_NAMES = {
    0: "background",
    1: "Latin/English",
    2: "Telugu",
    3: "Hindi",
    4: "Bangla",
}
NUM_REAL_CLASSES = 4  # excludes background
# Row/col order used in the printed matrix: background + 4 real classes
LABELS_FOR_MATRIX = [0, 1, 2, 3, 4]

os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Load model ─────────────────────────────────────────────────────────
model = get_model(num_classes=5)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
model.roi_heads.nms_thresh = NMS_THRESH
model.roi_heads.score_thresh = SCORE_THRESH
model.roi_heads.detections_per_img = 100
model.to(device)
print("Model loaded!")

# ── Load test split ───────────────────────────────────────────────────
full_dataset = MyDataset(Image=IMAGE_DIR, Annotation=ANNOT_DIR)

if os.path.exists(TEST_INDICES_PATH):
    test_indices = torch.load(TEST_INDICES_PATH)
    print(f"Loaded test split: {len(test_indices)} images")
else:
    raise FileNotFoundError(
        f"Could not find {TEST_INDICES_PATH}. Run inference.py once in "
        f"dataset mode first so the test split is generated/saved."
    )

test_subset = torch.utils.data.Subset(full_dataset, test_indices)
test_loader = torch.utils.data.DataLoader(
    test_subset, batch_size=1, shuffle=False, collate_fn=collate_fn
)


# ── IoU helper ─────────────────────────────────────────────────────────
def box_iou(box_a, box_b):
    """box_a, box_b: [x1, y1, x2, y2]"""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


# ── Confusion matrix accumulator ──────────────────────────────────────
# rows = ground truth, cols = predicted. Index 0 = "background" meaning:
#   row 0 = false positive (model predicted a script where none existed)
#   col 0 = false negative (model missed a real box, i.e. predicted nothing)
conf_matrix = np.zeros((5, 5), dtype=np.int64)

total_images = 0

with torch.inference_mode():
    for images, targets in test_loader:
        total_images += 1
        image = images[0].to(device)
        gt_boxes = targets[0]["boxes"].tolist()
        gt_labels = targets[0]["labels"].tolist()

        pred = model([image])[0]
        pred_boxes = pred["boxes"].tolist()
        pred_labels = pred["labels"].tolist()
        pred_scores = pred["scores"].tolist()

        # Filter predictions by score threshold, sort by score descending
        # so the most confident predictions get first pick of matches.
        preds = [
            (b, l, s) for b, l, s in zip(pred_boxes, pred_labels, pred_scores)
            if s >= SCORE_THRESH
        ]
        preds.sort(key=lambda x: x[2], reverse=True)

        gt_matched = [False] * len(gt_boxes)

        for p_box, p_label, p_score in preds:
            best_iou = 0.0
            best_gt_idx = -1
            for i, g_box in enumerate(gt_boxes):
                if gt_matched[i]:
                    continue
                iou = box_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = i

            if best_iou >= IOU_MATCH_THRESH and best_gt_idx != -1:
                gt_matched[best_gt_idx] = True
                gt_label = gt_labels[best_gt_idx]
                conf_matrix[gt_label][p_label] += 1
            else:
                # False positive: predicted a box that doesn't match any gt
                conf_matrix[0][p_label] += 1

        # Any ground-truth boxes never matched = missed detections
        for i, matched in enumerate(gt_matched):
            if not matched:
                conf_matrix[gt_labels[i]][0] += 1

        if total_images % 20 == 0:
            print(f"Processed {total_images}/{len(test_loader)} images...")

print(f"\nDone. Processed {total_images} images.\n")

# ── Print raw confusion matrix ────────────────────────────────────────
names = [CLASS_NAMES[i] for i in LABELS_FOR_MATRIX]
col_width = max(len(n) for n in names) + 2

print("=" * 90)
print("CONFUSION MATRIX  (rows = ground truth, cols = predicted)")
print("=" * 90)
header = " " * (col_width + 12) + "".join(f"{n:>{col_width}}" for n in names)
print(header)
for i, row_name in zip(LABELS_FOR_MATRIX, names):
    row_str = f"{row_name:<{col_width+12}}"
    for j in LABELS_FOR_MATRIX:
        row_str += f"{conf_matrix[i][j]:>{col_width}}"
    print(row_str)
print("=" * 90)
print("Row 'background', col X  = False Positives for class X (predicted but no real box there)")
print("Col 'background', row Y  = False Negatives for class Y (real box missed entirely)")
print("=" * 90)

# ── Per-class precision / recall / F1 ─────────────────────────────────
print("\n" + "=" * 90)
print(f"{'Class':<16}{'TP':>8}{'FP':>8}{'FN':>8}{'Precision':>12}{'Recall':>10}{'F1':>8}")
print("=" * 90)

for cls_id in range(1, 5):
    tp = conf_matrix[cls_id][cls_id]
    fp = conf_matrix[:, cls_id].sum() - tp   # all predictions of this class that were wrong
    fn = conf_matrix[cls_id, :].sum() - tp   # all true boxes of this class not correctly predicted

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    print(f"{CLASS_NAMES[cls_id]:<16}{tp:>8}{fp:>8}{fn:>8}{precision:>12.3f}{recall:>10.3f}{f1:>8.3f}")

print("=" * 90)

# ── Specific confusion pairs of interest ──────────────────────────────
print("\nKey confusion pairs:")
for a in range(1, 5):
    for b in range(1, 5):
        if a != b and conf_matrix[a][b] > 0:
            print(f"  True {CLASS_NAMES[a]:<14} -> Predicted {CLASS_NAMES[b]:<14}: {conf_matrix[a][b]} times")

# ── Save heatmap plot ──────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(conf_matrix, cmap="Blues")

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Script Detection Confusion Matrix")

    for i in range(len(names)):
        for j in range(len(names)):
            val = conf_matrix[i][j]
            color = "white" if val > conf_matrix.max() / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    plot_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    fig.savefig(plot_path, dpi=150)
    print(f"\nSaved confusion matrix heatmap to: {plot_path}")
except ImportError:
    print("\n(matplotlib not installed — skipping heatmap image, but the printed matrix above is complete)")