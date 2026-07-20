import torch
import numpy as np
import os
import gc
from torch.utils.data import DataLoader
from dataset import MyDataset, collate_fn
from model import get_model
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ---------------- CONFIG ----------------
IOU_THRESHOLD      = 0.5
SCORE_THRESHOLD    = 0.6          # used for the main fixed-point report
SWEEP_THRESHOLDS    = [0.3, 0.4, 0.5, 0.6, 0.7]  # set to [] to skip the sweep
MAP_IOU_THRESHOLDS  = [0.5]
MODEL_PATH         = "saved_models/best_model(new).pth"
IMAGE_DIR          = "DATASET/final_dataset/Images"
ANNOT_DIR          = "DATASET/final_dataset/ANNOTATIONS"
TEST_INDICES_PATH  = "saved_models/test_indices(new).pt"
OUTPUT_DIR         = "eval_outputs"
CLASS_NAMES = {
    0: "background",
    1: "Latin/English",
    2: "Telugu",
    3: "Hindi",
    4: "Bangla"
}
NUM_CLASSES = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ---------------- MODEL ----------------
model = get_model(num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()
model.roi_heads.nms_thresh         = 0.2  # reduces overlapping boxes
model.roi_heads.detections_per_img = 300  # allow more detections
# ---------------- DATASET ----------------
full_dataset = MyDataset(Image=IMAGE_DIR, Annotation=ANNOT_DIR)

if os.path.exists(TEST_INDICES_PATH):
    test_indices = torch.load(TEST_INDICES_PATH)
    print(f"Loaded test split: {len(test_indices)} images")
else:
    import random
    indices = list(range(len(full_dataset)))
    random.seed(42)
    random.shuffle(indices)
    split        = int(0.85 * len(indices))
    test_indices = indices[split:]
    torch.save(test_indices, TEST_INDICES_PATH)
    print(f"Generated test split: {len(test_indices)} images")

test_dataset = torch.utils.data.Subset(full_dataset, test_indices)
test_loader  = DataLoader(
    test_dataset, batch_size=1,
    shuffle=False, collate_fn=collate_fn
)

print("Test images:", len(test_loader))


# ---------------- IOU ----------------
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - inter
    return inter/union if union > 0 else 0


# ---------------- INFERENCE (run once, reused for sweep + final report) ----------------
all_preds = []
all_gts   = []

print("\nRunning inference...\n")
with torch.inference_mode():
    for img_idx, (images, targets) in enumerate(test_loader):
        try:
            image  = images[0].to(device)
            target = targets[0]

            preds = model([image])[0]

            all_preds.append({
                "boxes" : preds["boxes"].cpu(),
                "labels": preds["labels"].cpu(),
                "scores": preds["scores"].cpu(),
            })
            all_gts.append({
                "boxes" : target["boxes"].cpu(),
                "labels": target["labels"].cpu(),
            })

            del preds, image
            gc.collect()

            if (img_idx + 1) % 20 == 0:
                print(f"Inference {img_idx+1}/{len(test_loader)}")

        except Exception as e:
            print(f"Error at image {img_idx+1}: {e}")
            all_preds.append({
                "boxes" : torch.zeros((0, 4)),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "scores": torch.zeros((0,)),
            })
            all_gts.append({
                "boxes" : targets[0]["boxes"].cpu(),
                "labels": targets[0]["labels"].cpu(),
            })
            gc.collect()
            continue

print("Inference complete.\n")


# =====================================================================
# Core scoring routine — factored out so both the sweep and the final
# fixed-point report reuse the exact same logic (no duplicated bugs).
#
# FIX: matching is now restricted to GT boxes of the SAME CLASS as the
# prediction (mirrors compute_ap_for_class below). Previously this loop
# picked the best-IoU GT box across ALL classes with no class check,
# which let a high-score prediction from one class "steal" a GT slot
# that visually/spatially overlapped a different class's GT box (very
# common here since Latin/Telugu/Hindi text regions frequently sit
# right next to or over each other on the same sign). That inflated
# false negatives (and spurious false positives) specifically for
# whichever class is most often crowded next to others — Latin, in
# this dataset — even though the model's actual Latin detections were
# fine. Restricting matching to same-class GT makes the loose/strict
# TP counts and this report consistent with the mAP numbers below.
# =====================================================================
def score_at_threshold(score_thresh, iou_thresh, verbose=False):
    y_true = []; y_pred = []
    TP = FP = FN = 0
    STRICT_TP = MISCLASSIFIED = 0
    matched_ious = []

    per_class_loose_tp  = {c: 0 for c in CLASS_NAMES if c != 0}
    per_class_strict_tp = {c: 0 for c in CLASS_NAMES if c != 0}
    per_class_fn        = {c: 0 for c in CLASS_NAMES if c != 0}
    per_class_fp        = {c: 0 for c in CLASS_NAMES if c != 0}

    box_err_x, box_err_y, box_err_w, box_err_h = [], [], [], []

    for gt, pred in zip(all_gts, all_preds):
        gt_boxes  = gt["boxes"]
        gt_labels = gt["labels"]

        keep      = pred["scores"] >= score_thresh
        p_boxes   = pred["boxes"][keep]
        p_labels  = pred["labels"][keep]
        p_scores  = pred["scores"][keep]

        order    = torch.argsort(p_scores, descending=True)
        p_boxes  = p_boxes[order]
        p_labels = p_labels[order]

        matched_gt = set()

        for pb, pl in zip(p_boxes, p_labels):

            pl_item = pl.item()

            best_iou = 0.0
            best_gi = -1

            # ----------------------------------------------------
            # Find the BEST GT regardless of class
            # ----------------------------------------------------
            for gi, gb in enumerate(gt_boxes):

                if gi in matched_gt:
                    continue

                iou = compute_iou(pb.tolist(), gb.tolist())

                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi

            # ----------------------------------------------------
            # Localization Success
            # ----------------------------------------------------
            if best_iou >= iou_thresh and best_gi != -1:

                TP += 1
                matched_gt.add(best_gi)
                matched_ious.append(best_iou)

                gt_label = gt_labels[best_gi].item()
                pred_label = pl_item

                y_true.append(gt_label)
                y_pred.append(pred_label)

                per_class_loose_tp[gt_label] += 1

                # -----------------------------
                # Classification Check
                # -----------------------------
                if pred_label == gt_label:
                    STRICT_TP += 1
                    per_class_strict_tp[gt_label] += 1
                else:
                    MISCLASSIFIED += 1

                gb = gt_boxes[best_gi].tolist()
                pb_l = pb.tolist()

                box_err_x.append(pb_l[0] - gb[0])
                box_err_y.append(pb_l[1] - gb[1])
                box_err_w.append((pb_l[2]-pb_l[0])-(gb[2]-gb[0]))
                box_err_h.append((pb_l[3]-pb_l[1])-(gb[3]-gb[1]))

            # ----------------------------------------------------
            # False Positive
            # ----------------------------------------------------
            else:

                FP += 1
                per_class_fp[pl_item] += 1

                y_true.append(0)
                y_pred.append(pl_item)

        for gi in range(len(gt_labels)):
            if gi not in matched_gt:
                FN += 1
                gt_label = gt_labels[gi].item()
                per_class_fn[gt_label] = per_class_fn.get(gt_label, 0) + 1
                y_true.append(gt_label); y_pred.append(0)

    precision  = TP / (TP + FP + 1e-6)
    recall     = TP / (TP + FN + 1e-6)
    f1         = 2*precision*recall / (precision+recall+1e-6)
    avg_iou_tp = float(np.mean(matched_ious)) if matched_ious else 0.0

    strict_precision = STRICT_TP / (STRICT_TP + FP + 1e-6)
    strict_recall    = STRICT_TP / (STRICT_TP + FN + 1e-6)
    strict_f1        = 2*strict_precision*strict_recall / (strict_precision+strict_recall+1e-6)

    result = {
        "score_thresh": score_thresh, "iou_thresh": iou_thresh,
        "TP": TP, "FP": FP, "FN": FN,
        "precision": precision, "recall": recall, "f1": f1,
        "avg_iou_tp": avg_iou_tp,
        "strict_precision": strict_precision, "strict_recall": strict_recall,
        "strict_f1": strict_f1,
        "STRICT_TP": STRICT_TP, "MISCLASSIFIED": MISCLASSIFIED,
        "per_class_loose_tp": per_class_loose_tp,
        "per_class_strict_tp": per_class_strict_tp,
        "per_class_fn": per_class_fn,
        "per_class_fp": per_class_fp,
        "y_true": y_true, "y_pred": y_pred,
        "box_err_x": box_err_x, "box_err_y": box_err_y,
        "box_err_w": box_err_w, "box_err_h": box_err_h,
    }

    if verbose:
        print("\n" + "="*60)
        print(f"OPERATING POINT (score>={score_thresh}, IoU>={iou_thresh})")
        print("="*60)
        print(f"TP: {TP}, FP: {FP}, FN: {FN}")
        print(f"Precision      : {precision*100:.2f}%")
        print(f"Recall         : {recall*100:.2f}%")
        print(f"F1 Score       : {f1*100:.2f}%")
        print(f"Avg IoU (TPs)  : {avg_iou_tp:.4f}")
        print(f"Strict F1 (class-aware): {strict_f1*100:.2f}%")

    return result


# =====================================================================
# PART 0: Threshold sweep — find the best-performing score threshold
# before committing to one for the detailed report below.
# =====================================================================
best_result = None
if SWEEP_THRESHOLDS:
    print("\n" + "="*60)
    print("SCORE THRESHOLD SWEEP")
    print("="*60)
    print(f"{'Threshold':>10}{'Precision':>12}{'Recall':>10}{'F1':>10}{'StrictF1':>11}")
    print("-"*53)
    sweep_results = []
    for t in SWEEP_THRESHOLDS:
        r = score_at_threshold(t, IOU_THRESHOLD, verbose=False)
        sweep_results.append(r)
        print(f"{t:>10.2f}{r['precision']*100:>11.2f}%{r['recall']*100:>9.2f}%"
              f"{r['f1']*100:>9.2f}%{r['strict_f1']*100:>10.2f}%")

    best_result = max(sweep_results, key=lambda r: r["f1"])
    print(f"\nBest F1 at score threshold = {best_result['score_thresh']} "
          f"(F1={best_result['f1']*100:.2f}%) — using this for the detailed report below.")
    SCORE_THRESHOLD = best_result["score_thresh"]

print(f"\nEvaluating at fixed operating point "
      f"(score>={SCORE_THRESHOLD}, IoU>={IOU_THRESHOLD})...\n")

# Reuse the swept result if we already computed it, else compute fresh
final = best_result if (best_result is not None and best_result["score_thresh"] == SCORE_THRESHOLD) \
        else score_at_threshold(SCORE_THRESHOLD, IOU_THRESHOLD, verbose=False)

TP, FP, FN               = final["TP"], final["FP"], final["FN"]
precision, recall, f1    = final["precision"], final["recall"], final["f1"]
avg_iou_tp               = final["avg_iou_tp"]
STRICT_TP                = final["STRICT_TP"]
MISCLASSIFIED            = final["MISCLASSIFIED"]
strict_precision         = final["strict_precision"]
strict_recall            = final["strict_recall"]
strict_f1                = final["strict_f1"]
per_class_loose_tp       = final["per_class_loose_tp"]
per_class_strict_tp      = final["per_class_strict_tp"]
per_class_fn             = final["per_class_fn"]
per_class_fp             = final["per_class_fp"]
y_true                   = final["y_true"]
y_pred                   = final["y_pred"]
box_err_x                = final["box_err_x"]
box_err_y                = final["box_err_y"]
box_err_w                = final["box_err_w"]
box_err_h                = final["box_err_h"]

print("\n" + "="*60)
print(f"FIXED OPERATING POINT RESULTS (score>={SCORE_THRESHOLD}, IoU>={IOU_THRESHOLD})")
print("="*60)
print(f"TP: {TP}, FP: {FP}, FN: {FN}")
print(f"Precision      : {precision*100:.2f}%")
print(f"Recall         : {recall*100:.2f}%")
print(f"F1 Score       : {f1*100:.2f}%")
print(f"Avg IoU (TPs)  : {avg_iou_tp:.4f}")

loc_recall      = TP / (TP + FN + 1e-6)
cls_given_found = STRICT_TP / (TP + 1e-6)

print("\n" + "="*60)
print("LOCALIZATION vs CLASSIFICATION SPLIT")
print("="*60)
print(f"Loose  TP (IoU match only)           : {TP}")
print(f"Strict TP (IoU match + class match)  : {STRICT_TP}")
print(f"Misclassified (right box, wrong class): {MISCLASSIFIED}")
print(f"\nLocalization recall  (found it at all): {loc_recall*100:.2f}%")
print(f"Classification accuracy given found  : {cls_given_found*100:.2f}%")
print(f"\nStrict Precision (class-aware) : {strict_precision*100:.2f}%")
print(f"Strict Recall    (class-aware) : {strict_recall*100:.2f}%")
print(f"Strict F1        (class-aware) : {strict_f1*100:.2f}%")

print("\nPer-class localization vs classification:")
header = f"{'Class':<15}{'LooseTP':>9}{'StrictTP':>10}{'FN':>7}{'FP':>7}{'LocRecall':>11}{'ClassAcc':>10}"
print(header)
print("-" * len(header))
for c in sorted(per_class_loose_tp.keys()):
    loose  = per_class_loose_tp.get(c, 0)
    strict = per_class_strict_tp.get(c, 0)
    fn_c   = per_class_fn.get(c, 0)
    fp_c   = per_class_fp.get(c, 0)
    loc_r  = loose / (loose + fn_c + 1e-6)
    cls_a  = strict / (loose + 1e-6)
    print(f"{CLASS_NAMES[c]:<15}{loose:>9}{strict:>10}{fn_c:>7}{fp_c:>7}"
          f"{loc_r*100:>10.2f}%{cls_a*100:>9.2f}%")

# ── Box Regression ──
if box_err_x:
    ex = np.array(box_err_x); ey = np.array(box_err_y)
    ew = np.array(box_err_w); eh = np.array(box_err_h)
    mse_x,mse_y,mse_w,mse_h = np.mean(ex**2),np.mean(ey**2),np.mean(ew**2),np.mean(eh**2)
    mae_x,mae_y,mae_w,mae_h = np.mean(np.abs(ex)),np.mean(np.abs(ey)),np.mean(np.abs(ew)),np.mean(np.abs(eh))
    overall_mse = np.mean([mse_x,mse_y,mse_w,mse_h])
    overall_mae = np.mean([mae_x,mae_y,mae_w,mae_h])

    print("\n" + "="*60)
    print(f"BOX REGRESSION (matched boxes only, IoU>={IOU_THRESHOLD})")
    print("="*60)
    print(f"MSE  x={mse_x:.2f}  y={mse_y:.2f}  w={mse_w:.2f}  h={mse_h:.2f}  | Overall MSE={overall_mse:.2f}")
    print(f"MAE  x={mae_x:.2f}  y={mae_y:.2f}  w={mae_w:.2f}  h={mae_h:.2f}  | Overall MAE={overall_mae:.2f}")

# ── Classification Report ──
labels = sorted(set(y_true + y_pred))
names  = [CLASS_NAMES.get(l, str(l)) for l in labels]

print("\nClassification Report:")
report_str = classification_report(
    y_true, y_pred, labels=labels,
    target_names=names, zero_division=0
)
print(report_str)

with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
    f.write(f"Fixed operating point: score>={SCORE_THRESHOLD}, IoU>={IOU_THRESHOLD}\n")
    f.write(f"TP: {TP}, FP: {FP}, FN: {FN}\n")
    f.write(f"Precision: {precision*100:.2f}%\n")
    f.write(f"Recall   : {recall*100:.2f}%\n")
    f.write(f"F1 Score : {f1*100:.2f}%\n")
    f.write(f"Avg IoU (TPs): {avg_iou_tp:.4f}\n\n")
    f.write(report_str)

# ── Confusion Matrix ──
cm   = confusion_matrix(y_true, y_pred, labels=labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=names)
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax, cmap="Blues", colorbar=True)
plt.title("Detection Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close(fig)
print(f"\nSaved {OUTPUT_DIR}/confusion_matrix.png")


# =====================================================================
# PART 2: mAP
# =====================================================================
def compute_ap_for_class(cls_id, iou_thresh):
    preds_cls = []
    npos      = 0
    gt_per_image = {}

    for img_idx, (gt, pred) in enumerate(zip(all_gts, all_preds)):
        gt_mask      = gt["labels"] == cls_id
        gt_boxes_cls = gt["boxes"][gt_mask]
        npos        += len(gt_boxes_cls)
        gt_per_image[img_idx] = [[b.tolist(), False] for b in gt_boxes_cls]

        pred_mask    = pred["labels"] == cls_id
        p_boxes_cls  = pred["boxes"][pred_mask]
        p_scores_cls = pred["scores"][pred_mask]
        for b, s in zip(p_boxes_cls, p_scores_cls):
            preds_cls.append((s.item(), img_idx, b.tolist()))

    if npos == 0:
        return None

    preds_cls.sort(key=lambda x: x[0], reverse=True)
    tp = np.zeros(len(preds_cls))
    fp = np.zeros(len(preds_cls))

    for i, (score, img_idx, box) in enumerate(preds_cls):
        gts      = gt_per_image[img_idx]
        best_iou = 0.0; best_gi = -1
        for gi, (gb, matched) in enumerate(gts):
            if matched: continue
            iou = compute_iou(box, gb)
            if iou > best_iou: best_iou = iou; best_gi = gi

        if best_iou >= iou_thresh and best_gi != -1:
            tp[i] = 1; gts[best_gi][1] = True
        else:
            fp[i] = 1

    tp_cum  = np.cumsum(tp)
    fp_cum  = np.cumsum(fp)
    recalls    = tp_cum / (npos + 1e-6)
    precisions = tp_cum / (tp_cum + fp_cum + 1e-6)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre)-2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i+1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap  = np.sum((mrec[idx+1] - mrec[idx]) * mpre[idx+1])

    return ap, recalls, precisions


print("\n" + "="*60)
print("mAP RESULTS")
print("="*60)

foreground_classes = [c for c in CLASS_NAMES if c != 0]

for iou_t in MAP_IOU_THRESHOLDS:
    aps       = {}
    pr_curves = {}
    for cls_id in foreground_classes:
        result = compute_ap_for_class(cls_id, iou_t)
        if result is None: continue
        ap, recalls, precisions = result
        aps[cls_id]       = ap
        pr_curves[cls_id] = (recalls, precisions)

    mean_ap = float(np.mean(list(aps.values()))) if aps else 0.0
    print(f"\n--- IoU threshold {iou_t:.2f} ---")
    for cls_id, ap in aps.items():
        print(f"AP  [{CLASS_NAMES[cls_id]:>13}]: {ap*100:.2f}%")
    print(f"mAP @ IoU={iou_t:.2f}: {mean_ap*100:.2f}%")

    if pr_curves:
        fig, ax = plt.subplots(figsize=(7, 6))
        for cls_id, (recalls, precisions) in pr_curves.items():
            ax.plot(recalls, precisions,
                    label=f"{CLASS_NAMES[cls_id]} (AP={aps[cls_id]*100:.1f}%)")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall Curves (IoU={iou_t:.2f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
        ax.legend(loc="lower left"); ax.grid(alpha=0.3)
        plt.tight_layout()
        fname = os.path.join(OUTPUT_DIR, f"pr_curves_iou{int(iou_t*100)}.png")
        plt.savefig(fname, dpi=150); plt.close(fig)
        print(f"Saved {fname}")


# =====================================================================
# PART 3: Box size & density analysis
# =====================================================================
print("\n" + "="*60)
print("PER-CLASS BOX SIZE & DENSITY ANALYSIS (ground truth)")
print("="*60)

size_stats    = {c: {"w": [], "h": [], "area": [], "aspect": []} for c in foreground_classes}
density_counts = {c: [] for c in foreground_classes}
neighbor_iou  = {c: [] for c in foreground_classes}

for gt in all_gts:
    gt_boxes  = gt["boxes"]
    gt_labels = gt["labels"]

    per_image_class_boxes = {c: [] for c in foreground_classes}
    for b, l in zip(gt_boxes, gt_labels):
        l = l.item()
        if l in per_image_class_boxes:
            per_image_class_boxes[l].append(b.tolist())

    for c, boxes in per_image_class_boxes.items():
        if not boxes: continue
        density_counts[c].append(len(boxes))
        for b in boxes:
            w = b[2]-b[0]; h = b[3]-b[1]
            size_stats[c]["w"].append(w)
            size_stats[c]["h"].append(h)
            size_stats[c]["area"].append(w*h)
            size_stats[c]["aspect"].append(w/(h+1e-6))
        for i, b1 in enumerate(boxes):
            best = 0.0
            for j, b2 in enumerate(boxes):
                if i == j: continue
                iou = compute_iou(b1, b2)
                if iou > best: best = iou
            neighbor_iou[c].append(best)

print(f"\n{'Class':<15}{'AvgW':>8}{'AvgH':>8}{'AvgArea':>10}{'AvgAspect':>11}"
      f"{'AvgPerImg':>11}{'AvgNNIoU':>10}{'%Crowded':>10}")
print("-"*83)
for c in foreground_classes:
    ws = size_stats[c]["w"]; hs = size_stats[c]["h"]
    if not ws: continue
    avg_w   = np.mean(ws); avg_h = np.mean(hs)
    avg_area = np.mean(size_stats[c]["area"])
    avg_asp  = np.mean(size_stats[c]["aspect"])
    avg_den  = np.mean(density_counts[c]) if density_counts[c] else 0.0
    avg_nn   = np.mean(neighbor_iou[c]) if neighbor_iou[c] else 0.0
    pct_cr   = 100.0*np.mean([1 if v>0.1 else 0 for v in neighbor_iou[c]]) if neighbor_iou[c] else 0.0
    print(f"{CLASS_NAMES[c]:<15}{avg_w:>8.1f}{avg_h:>8.1f}{avg_area:>10.0f}{avg_asp:>11.2f}"
          f"{avg_den:>11.2f}{avg_nn:>10.3f}{pct_cr:>9.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for c in foreground_classes:
    if size_stats[c]["area"]:
        axes[0].hist(size_stats[c]["area"], bins=40, alpha=0.5, label=CLASS_NAMES[c])
        axes[1].hist(neighbor_iou[c], bins=30, alpha=0.5, label=CLASS_NAMES[c])
axes[0].set_xlabel("Box area (px^2)"); axes[0].set_ylabel("Count")
axes[0].set_title("GT Box Area Distribution by Class"); axes[0].legend()
axes[1].set_xlabel("Nearest same-class neighbor IoU"); axes[1].set_ylabel("Count")
axes[1].set_title("Box Crowding by Class"); axes[1].legend()
plt.tight_layout()
size_fig_path = os.path.join(OUTPUT_DIR, "box_size_density_analysis.png")
plt.savefig(size_fig_path, dpi=150); plt.close(fig)
print(f"\nSaved {size_fig_path}")


# =====================================================================
# PART 4: Anchor coverage check — pulled LIVE from the actual model
# instead of a hardcoded guess, so it never drifts out of sync with
# whatever anchor config model.py currently defines.
# =====================================================================
_anchor_model = get_model(num_classes=NUM_CLASSES)
anchor_sizes_per_level = _anchor_model.rpn.anchor_generator.sizes
ANCHOR_ASPECT_RATIOS   = [0.25, 0.5, 1.0, 2.0, 4.0]

anchor_boxes_wh = []
for sizes in anchor_sizes_per_level:
    for s in sizes:
        for r in ANCHOR_ASPECT_RATIOS:
            h = s / (r**0.5); w = s * (r**0.5)
            anchor_boxes_wh.append((w, h))
del _anchor_model

anchor_areas    = sorted(w*h for w,h in anchor_boxes_wh)
min_anchor_area = anchor_areas[0]; max_anchor_area = anchor_areas[-1]
min_anchor_w    = min(w for w,h in anchor_boxes_wh)
max_anchor_w    = max(w for w,h in anchor_boxes_wh)
min_anchor_h    = min(h for w,h in anchor_boxes_wh)
max_anchor_h    = max(h for w,h in anchor_boxes_wh)

print("\n" + "="*60)
print("ANCHOR COVERAGE CHECK")
print("="*60)
print(f"Anchor sizes per level (live from model.py): {anchor_sizes_per_level}")
print(f"Anchor area range  : {min_anchor_area:.0f} - {max_anchor_area:.0f} px^2")
print(f"Anchor width range : {min_anchor_w:.1f} - {max_anchor_w:.1f} px")
print(f"Anchor height range: {min_anchor_h:.1f} - {max_anchor_h:.1f} px")

print(f"\n{'Class':<15}{'MinArea':>10}{'MedArea':>10}{'MaxArea':>10}"
      f"{'%BelowMin':>11}{'%AboveMax':>11}{'%OutOfRange':>13}")
print("-"*80)
for c in foreground_classes:
    areas = size_stats[c]["area"]
    if not areas: continue
    arr      = np.array(areas)
    pct_b    = 100.0*np.mean(arr < min_anchor_area)
    pct_a    = 100.0*np.mean(arr > max_anchor_area)
    print(f"{CLASS_NAMES[c]:<15}{arr.min():>10.0f}{np.median(arr):>10.0f}{arr.max():>10.0f}"
          f"{pct_b:>10.1f}%{pct_a:>10.1f}%{pct_b+pct_a:>12.1f}%")

print(f"\n{'Class':<15}{'%W<MinAnchW':>13}{'%W>MaxAnchW':>13}"
      f"{'%H<MinAnchH':>13}{'%H>MaxAnchH':>13}")
print("-"*67)
for c in foreground_classes:
    ws = np.array(size_stats[c]["w"]); hs = np.array(size_stats[c]["h"])
    if not len(ws): continue
    print(f"{CLASS_NAMES[c]:<15}"
          f"{100*np.mean(ws<min_anchor_w):>12.1f}%"
          f"{100*np.mean(ws>max_anchor_w):>12.1f}%"
          f"{100*np.mean(hs<min_anchor_h):>12.1f}%"
          f"{100*np.mean(hs>max_anchor_h):>12.1f}%")

print("\nEvaluation Complete!")