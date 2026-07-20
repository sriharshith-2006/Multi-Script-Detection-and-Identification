import torch
from torchvision.ops import nms as torch_nms
from model import get_model
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
import os
import random

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ── Config ───────────────────────────────────────────────────────────
MODEL_PATH        = "saved_models/best_model(new).pth"
IMAGE_DIR         = "DATASET/final_dataset/Images"
ANNOT_DIR         = "DATASET/final_dataset/ANNOTATIONS"
OUTPUT_DIR        = "outputs"
TEST_INDICES_PATH = "saved_models/test_indices(new).pt"
THRESHOLD         = 0.5   # final score threshold for display

USE_CUSTOM_IMAGE  = True
CUSTOM_IMAGE_PATH = "src/test(3).png"  # place image in src folder, run from src
NUM_SAMPLES       = 20

DEBUG_RAW_PREDICTIONS = True  # set True to print every raw box before any filtering

CLASS_NAMES = {
    0: "background",
    1: "Latin/English",
    2: "Telugu",
    3: "Hindi",
    4: "Bangla"
}

SHORT_NAMES = {
    0: "BG",
    1: "Latin",
    2: "Telugu",
    3: "Hindi",
    4: "Bangla"
}

COLORS = {
    0: "white",
    1: "red",
    2: "green",
    3: "blue",
    4: "yellow"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── Load model ───────────────────────────────────────────────────────
model = get_model(num_classes=5)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# Inference thresholds — keep loose here, filter manually below
model.roi_heads.nms_thresh         = 0.15
model.roi_heads.score_thresh       = 0.4  # must be <= THRESHOLD
model.roi_heads.detections_per_img = 200

model.to(device)
print("Model loaded!")

transform = transforms.ToTensor()


# ── Dynamic font ─────────────────────────────────────────────────────
def get_font(box_h):
    size = max(5, min(20, int(box_h * 0.3)))
    try:
        return ImageFont.truetype("arial.ttf", size)
    except:
        return ImageFont.load_default()


# ── Inference function ───────────────────────────────────────────────
def run_inference(image_path, idx=1, total=1):
    image        = Image.open(image_path).convert("RGB")
    img_w, img_h = image.size
    img_tensor   = transform(image).to(device)

    with torch.inference_mode():
        predictions = model([img_tensor])[0]

    # ── RAW debug dump: everything the model proposed, before ANY filtering ──
    if DEBUG_RAW_PREDICTIONS:
        print(f"\n[RAW] {len(predictions['boxes'])} raw boxes before score/NMS/size filtering:")
        for box, label, score in zip(predictions['boxes'], predictions['labels'], predictions['scores']):
            rx1, ry1, rx2, ry2 = box.tolist()
            rw, rh = rx2 - rx1, ry2 - ry1
            rname = CLASS_NAMES.get(label.item(), "unknown")
            print(f"  label={rname:<15} score={score.item():.3f}  "
                  f"box=({rx1:.0f},{ry1:.0f},{rx2:.0f},{ry2:.0f})  w={rw:.0f} h={rh:.0f}")

    boxes  = predictions['boxes']
    labels = predictions['labels']
    scores = predictions['scores']

    # ── Score threshold filter ───────────────────────────────────────
    keep   = scores >= THRESHOLD
    boxes  = boxes[keep]
    labels = labels[keep]
    scores = scores[keep]

    # ── Apply NMS across all classes to remove duplicates ────────────
    if len(boxes) > 0:
        keep   = torch_nms(boxes, scores, iou_threshold=0.2)
        boxes  = boxes[keep]
        labels = labels[keep]
        scores = scores[keep]

    # ── Box size filters ─────────────────────────────────────────────
    max_box_area = img_w * img_h * 0.35  # max 35% of image
    max_box_w    = img_w * 0.85          # max 85% of image width
    max_box_h    = img_h * 0.45          # max 45% of image height

    draw     = ImageDraw.Draw(image)
    detected = 0

    print(f"\n{'='*65}")
    print(f"Image [{idx}/{total}]: {os.path.basename(image_path)}")
    print(f"Image Size: {img_w} x {img_h}")
    print(f"{'='*65}")
    print(f"{'#':<4} {'Script':<15} {'Score':>6}  "
          f"{'xmin':>6} {'ymin':>6} {'xmax':>6} {'ymax':>6}  "
          f"{'W':>5} {'H':>5}")
    print(f"{'-'*65}")

    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.tolist()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        w = x2 - x1
        h = y2 - y1

        label_id   = label.item()
        class_name = CLASS_NAMES.get(label_id, "unknown")
        short_name = SHORT_NAMES.get(label_id, "?")
        color      = COLORS.get(label_id, "white")

        # Skip oversized or invalid boxes (class_name/short_name now defined above,
        # so these prints no longer crash with NameError)
        if w * h > max_box_area:
            print(f"Rejected (area): {class_name} w={w} h={h} area={w*h} > {max_box_area:.0f}")
            continue
        if w > max_box_w:
            print(f"Rejected (width): {class_name} w={w} > {max_box_w:.0f}")
            continue
        if h > max_box_h:
            print(f"Rejected (height): {class_name} h={h} > {max_box_h:.0f}")
            continue
        if w <= 0 or h <= 0:
            continue

        detected += 1

        # Terminal output
        print(f"{detected:<4} {class_name:<15} {score:>6.2f}  "
              f"{x1:>6} {y1:>6} {x2:>6} {y2:>6}  {w:>5} {h:>5}")

        # Draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        # Dynamic font
        font = get_font(h)
        text = f"{short_name} {score:.2f}"

        # Label above box, inside image bounds
        bbox_text = draw.textbbox((x1, y1), text, font=font)
        label_h   = bbox_text[3] - bbox_text[1]
        label_w   = bbox_text[2] - bbox_text[0]

        lx1 = max(0, x1)
        ly1 = max(0, y1 - label_h - 4)
        lx2 = min(img_w, lx1 + label_w + 4)
        ly2 = ly1 + label_h + 4

        draw.rectangle([lx1, ly1, lx2, ly2], fill=color)
        draw.text((lx1+2, ly1+2), text, fill="black", font=font)

    print(f"{'-'*65}")
    print(f"Total detections: {detected}")

    image_name  = os.path.basename(image_path)
    output_path = os.path.join(OUTPUT_DIR, f"output_{image_name}")
    image.save(output_path)
    print(f"Saved: {output_path}")

    return image, output_path


# ── Custom image mode ────────────────────────────────────────────────
if USE_CUSTOM_IMAGE:
    print(f"\nRunning inference on: {CUSTOM_IMAGE_PATH}\n")
    image, output_path = run_inference(CUSTOM_IMAGE_PATH)
    image.show()

# ── Test dataset mode ────────────────────────────────────────────────
else:
    from dataset import MyDataset

    full_dataset = MyDataset(Image=IMAGE_DIR, Annotation=ANNOT_DIR)
    image_files  = None
    for attr in ("image_files", "images", "image_paths", "img_files", "files"):
        if hasattr(full_dataset, attr):
            image_files = getattr(full_dataset, attr)
            break

    if image_files is None:
        raise AttributeError("Could not find image file list on MyDataset.")

    print(f"Total dataset size: {len(full_dataset)}")

    if os.path.exists(TEST_INDICES_PATH):
        test_indices = torch.load(TEST_INDICES_PATH)
        print(f"Loaded test split: {len(test_indices)} images")
    else:
        total   = len(full_dataset)
        indices = list(range(total))
        random.seed(42)
        random.shuffle(indices)
        split        = int(0.85 * total)
        test_indices = indices[split:]
        torch.save(test_indices, TEST_INDICES_PATH)
        print(f"Generated test split: {len(test_indices)} images")

    def resolve_image_path(entry):
        entry = str(entry)
        if os.path.isabs(entry) or os.path.exists(entry):
            return entry
        return os.path.join(IMAGE_DIR, entry)

    test_image_paths = [resolve_image_path(image_files[i]) for i in test_indices]

    random.seed(42)
    sampled_paths = random.sample(test_image_paths, min(NUM_SAMPLES, len(test_image_paths)))
    print(f"\nRunning inference on {len(sampled_paths)} random test images...\n")

    for idx, image_path in enumerate(sampled_paths):
        run_inference(image_path, idx+1, len(sampled_paths))

    print(f"\nDone! All outputs saved in '{OUTPUT_DIR}' folder.")