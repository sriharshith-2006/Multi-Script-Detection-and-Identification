import os
import time
import random
import torch
import numpy as np
from torch.utils.data import DataLoader, WeightedRandomSampler
from dataset import MyDataset, collate_fn
from model import get_model

IMAGE_DIR   = "DATASET/final_dataset/Images"
ANNOT_DIR   = "DATASET/final_dataset/ANNOTATIONS"
NUM_CLASSES = 5
BATCH_SIZE  = 2    # safe for Kaggle GPU memory
LR          = 0.005
NUM_EPOCHS  = 30
SAVE_DIR    = "saved_models"
IOU_THRESH  = 0.5
CLASS_NAMES = {1: "Latin/English", 2: "Telugu", 3: "Hindi", 4: "Bangla"}
os.makedirs(SAVE_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
full_dataset = MyDataset(Image=IMAGE_DIR, Annotation=ANNOT_DIR)
total        = len(full_dataset)
indices      = list(range(total))
random.seed(42)
random.shuffle(indices)
split         = int(0.85 * total)
train_indices = indices[:split]
test_indices  = indices[split:]
torch.save(test_indices, os.path.join(SAVE_DIR, "test_indices.pt"))
print(f"Total: {total} | Train: {len(train_indices)} | Test: {len(test_indices)}")
train_dataset = MyDataset(
    Image=IMAGE_DIR, Annotation=ANNOT_DIR,
    indices=train_indices, augment=True
)
train_eval_dataset = MyDataset(
    Image=IMAGE_DIR, Annotation=ANNOT_DIR,
    indices=train_indices, augment=False
)

# ── Class-balanced sampling ──────────────────────────────────────────
# Raw dataset-wide box counts (from your stats) used to build inverse-
# frequency weights. Telugu is the rarest class, so it gets the highest
# per-box weight and images containing it get oversampled.
CLASS_BOX_COUNTS = {1: 4252, 2: 1177, 3: 2933, 4: 2685}
CLASS_WEIGHTS    = {c: 1.0 / n for c, n in CLASS_BOX_COUNTS.items()}

print("Building sampler weights (class-balanced, favors Telugu)...")
sample_weights = []
min_weight = min(CLASS_WEIGHTS.values())
for idx in train_indices:
    labels = train_dataset.get_labels(idx)["labels"]
    if len(labels) == 0:
        sample_weights.append(min_weight)
        continue
    # Use the max weight among boxes in this image so images containing
    # a rare class (e.g. Telugu) get pulled up regardless of what else
    # is in them.
    w = max(CLASS_WEIGHTS[int(l)] for l in labels.tolist())
    sample_weights.append(w)

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE,
    sampler=sampler, collate_fn=collate_fn,
    num_workers=2, pin_memory=False
)

train_eval_loader = DataLoader(
    train_eval_dataset, batch_size=BATCH_SIZE,
    shuffle=False, collate_fn=collate_fn
)
print("Batches per epoch:", len(train_loader))
model = get_model(NUM_CLASSES)
model.to(device)
optimizer = torch.optim.SGD(
    model.parameters(), lr=LR,
    momentum=0.9, weight_decay=0.0005
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=NUM_EPOCHS
)
start_epoch     = 0
best_loss       = float("inf")
checkpoint_file = os.path.join(SAVE_DIR, "checkpoint_latest.pth")
if os.path.exists(checkpoint_file):
    print("Resuming from checkpoint...")
    ckpt = torch.load(checkpoint_file, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    start_epoch = ckpt["epoch"]
    best_loss   = ckpt["best_loss"]
    print(f"Resumed from epoch {start_epoch}")
else:
    print("Training from scratch")


# ── IoU helper ───────────────────────────────────────────────────────
def box_iou_np(boxes1, boxes2):
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    area1 = (boxes1[:, 2]-boxes1[:, 0]) * (boxes1[:, 3]-boxes1[:, 1])
    area2 = (boxes2[:, 2]-boxes2[:, 0]) * (boxes2[:, 3]-boxes2[:, 1])
    lt    = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb    = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh    = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter/union, 0)

def xyxy_to_xywh(box):
    x1, y1, x2, y2 = box
    return np.array([x1, y1, x2-x1, y2-y1])


# ── Evaluation ───────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device, name="Eval", score_thresh=0.3):
    model.eval()

    tp = fp = fn = 0
    y_true_cls, y_pred_cls = [], []
    sq_x, sq_y, sq_w, sq_h = [], [], [], []
    ab_x, ab_y, ab_w, ab_h = [], [], [], []
    per_class_tp = {c: 0 for c in CLASS_NAMES}
    per_class_fp = {c: 0 for c in CLASS_NAMES}
    per_class_fn = {c: 0 for c in CLASS_NAMES}

    for images, targets in loader:
        images  = [img.to(device) for img in images]
        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            gt_boxes  = tgt["boxes"].cpu().numpy()
            gt_labels = tgt["labels"].cpu().numpy()
            keep      = out["scores"].cpu().numpy() >= score_thresh
            pb        = out["boxes"].cpu().numpy()[keep]
            pl        = out["labels"].cpu().numpy()[keep]
            ps        = out["scores"].cpu().numpy()[keep]

            if len(gt_boxes) == 0 and len(pb) == 0:
                continue
            if len(gt_boxes) == 0:
                fp += len(pb)
                for l in pl:
                    if l in per_class_fp: per_class_fp[l] += 1
                continue
            if len(pb) == 0:
                fn += len(gt_boxes)
                for l in gt_labels:
                    if l in per_class_fn: per_class_fn[l] += 1
                continue

            ious       = box_iou_np(pb, gt_boxes)
            order      = np.argsort(-ps)
            gt_matched = np.zeros(len(gt_boxes), dtype=bool)

            for pi in order:
                best_gt  = np.argmax(ious[pi])
                best_iou = ious[pi, best_gt]
                if best_iou >= IOU_THRESH and not gt_matched[best_gt]:
                    gt_matched[best_gt] = True
                    tp += 1
                    pred_lbl = pl[pi]; gt_lbl = gt_labels[best_gt]
                    y_true_cls.append(gt_lbl); y_pred_cls.append(pred_lbl)
                    if gt_lbl == pred_lbl and gt_lbl in per_class_tp:
                        per_class_tp[gt_lbl] += 1
                    else:
                        if pred_lbl in per_class_fp: per_class_fp[pred_lbl] += 1
                        if gt_lbl in per_class_fn:   per_class_fn[gt_lbl]   += 1
                    p_xywh = xyxy_to_xywh(pb[pi])
                    g_xywh = xyxy_to_xywh(gt_boxes[best_gt])
                    diff   = p_xywh - g_xywh
                    sq_x.append(diff[0]**2); ab_x.append(abs(diff[0]))
                    sq_y.append(diff[1]**2); ab_y.append(abs(diff[1]))
                    sq_w.append(diff[2]**2); ab_w.append(abs(diff[2]))
                    sq_h.append(diff[3]**2); ab_h.append(abs(diff[3]))
                else:
                    fp += 1
                    if pl[pi] in per_class_fp: per_class_fp[pl[pi]] += 1

            fn += (~gt_matched).sum()
            for gi, m in enumerate(gt_matched):
                if not m and gt_labels[gi] in per_class_fn:
                    per_class_fn[gt_labels[gi]] += 1

    precision    = tp/(tp+fp) if (tp+fp) > 0 else 0.0
    recall       = tp/(tp+fn) if (tp+fn) > 0 else 0.0
    f1           = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0.0
    cls_accuracy = sum(1 for t,p in zip(y_true_cls,y_pred_cls) if t==p)/len(y_true_cls) if y_true_cls else 0.0

    mse_x = float(np.mean(sq_x)) if sq_x else 0.0
    mse_y = float(np.mean(sq_y)) if sq_y else 0.0
    mse_w = float(np.mean(sq_w)) if sq_w else 0.0
    mse_h = float(np.mean(sq_h)) if sq_h else 0.0
    mae_x = float(np.mean(ab_x)) if ab_x else 0.0
    mae_y = float(np.mean(ab_y)) if ab_y else 0.0
    mae_w = float(np.mean(ab_w)) if ab_w else 0.0
    mae_h = float(np.mean(ab_h)) if ab_h else 0.0
    overall_mse = float(np.mean([mse_x,mse_y,mse_w,mse_h]))
    overall_mae = float(np.mean([mae_x,mae_y,mae_w,mae_h]))

    print(f"\n{'='*60}")
    print(f"{name} Results")
    print(f"{'='*60}")
    print(f"TP: {tp} | FP: {fp} | FN: {fn}")
    print(f"Precision      : {precision*100:.2f}%")
    print(f"Recall         : {recall*100:.2f}%")
    print(f"F1 Score       : {f1*100:.2f}%")
    print(f"Class Accuracy : {cls_accuracy*100:.2f}%")
    print(f"\nPer-class:")
    for c, cname in CLASS_NAMES.items():
        ctp,cfp,cfn = per_class_tp[c],per_class_fp[c],per_class_fn[c]
        cp = ctp/(ctp+cfp) if (ctp+cfp)>0 else 0.0
        cr = ctp/(ctp+cfn) if (ctp+cfn)>0 else 0.0
        print(f"  {cname:15s} TP={ctp:4d} FP={cfp:4d} FN={cfn:4d} | P={cp*100:5.2f}% R={cr*100:5.2f}%")
    print(f"\nBox Regression:")
    print(f"MSE x={mse_x:.2f} y={mse_y:.2f} w={mse_w:.2f} h={mse_h:.2f} | Overall={overall_mse:.2f}")
    print(f"MAE x={mae_x:.2f} y={mae_y:.2f} w={mae_w:.2f} h={mae_h:.2f} | Overall={overall_mae:.2f}")
    print(f"{'='*60}\n")

    model.train()
    return {"precision": precision, "recall": recall, "f1": f1,
            "cls_accuracy": cls_accuracy, "mse": overall_mse, "mae": overall_mae}


# ── Training loop ────────────────────────────────────────────────────
print("\nTraining Started...\n")
start_time = time.time()

for epoch in range(start_epoch, NUM_EPOCHS):
    model.train()
    epoch_loss   = 0
    epoch_losses = {}
    epoch_start  = time.time()

    print("=" * 60)
    print(f"Epoch {epoch+1}/{NUM_EPOCHS}")

    for batch_idx, (images, targets) in enumerate(train_loader):
        images  = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Skip empty batches
        if all(len(t["boxes"]) == 0 for t in targets):
            continue

        try:
            loss_dict = model(images, targets)
            loss      = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()

            epoch_loss += loss.item()
            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0) + v.item()

            if (batch_idx+1) % 20 == 0 or (batch_idx+1) == len(train_loader):
                comp = " | ".join(f"{k}: {v.item():.4f}" for k,v in loss_dict.items())
                print(f"Batch {batch_idx+1}/{len(train_loader)} | Total: {loss.item():.4f} | {comp}")

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"OOM at batch {batch_idx+1}, skipping...")
                torch.cuda.empty_cache()
                continue
            else:
                raise e

    scheduler.step()

    avg_loss   = epoch_loss / max(len(train_loader), 1)
    epoch_time = time.time() - epoch_start
    lr_now     = optimizer.param_groups[0]["lr"]

    print(f"\nAvg Loss : {avg_loss:.4f}")
    for k, v in epoch_losses.items():
        print(f"  {k:20s}: {v/len(train_loader):.4f}")
    print(f"LR       : {lr_now:.7f}")
    print(f"Time     : {epoch_time:.1f}s")

    # Save checkpoint
    ckpt = {
        "epoch"    : epoch + 1,
        "model"    : model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_loss": best_loss,
    }
    torch.save(ckpt, checkpoint_file)

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))
        print("Best model updated!")

    torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"epoch_{epoch+1}.pth"))

    # Evaluate every 5 epochs
    if (epoch + 1) % 5 == 0:
        print(f"\nEvaluating TRAIN set at epoch {epoch+1}...")
        evaluate(model, train_eval_loader, device,
                 name=f"Train Eval Epoch {epoch+1}")

# ── Final ────────────────────────────────────────────────────────────
torch.save(model.state_dict(), os.path.join(SAVE_DIR, "faster_rcnn_final.pth"))
print("\nTraining Complete!")
print(f"Best Loss : {best_loss:.4f}")
print(f"Total Time: {(time.time()-start_time)/60:.2f} min")

print("\nFinal TRAIN evaluation...")
evaluate(model, train_eval_loader, device, name="Final TRAIN Evaluation")

# ── Copy for download ─────────────────────────────────────────────────
import shutil
shutil.copy(os.path.join(SAVE_DIR, "best_model.pth"),        "/kaggle/working/best_model.pth")
shutil.copy(os.path.join(SAVE_DIR, "test_indices.pt"),       "/kaggle/working/test_indices.pt")
shutil.copy(os.path.join(SAVE_DIR, "faster_rcnn_final.pth"), "/kaggle/working/faster_rcnn_final.pth")

print("=" * 50)
print("FILES READY - DOWNLOAD NOW FROM OUTPUT PANEL!")
print("1. best_model.pth")
print("2. test_indices.pt")
print("3. faster_rcnn_final.pth")
print("=" * 50)