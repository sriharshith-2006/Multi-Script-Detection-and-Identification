import torch
import random
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import ToTensor
import torchvision.transforms.functional as F
import os
import random
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
class Augment:
    def __init__(self, strong=False):
        self.strong = strong
    def __call__(self, image, target):
        if random.random() > 0.5:
            image = F.hflip(image)
            w = image.shape[-1]
            boxes = target["boxes"].clone()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            target["boxes"] = boxes
        if random.random() > 0.5:
            image = F.adjust_brightness(image, random.uniform(0.6, 1.4))
        if random.random() > 0.5:
            image = F.adjust_contrast(image, random.uniform(0.6, 1.4))
        if random.random() > 0.5:
            image = F.adjust_saturation(image, random.uniform(0.6, 1.4))
        if self.strong and random.random() > 0.5:
            image = F.adjust_hue(image, random.uniform(-0.1, 0.1))
        if self.strong and random.random() > 0.5:
            image = F.adjust_sharpness(image, random.uniform(0.5, 2.0))
        if self.strong and random.random() > 0.85:
            image = F.rgb_to_grayscale(image, num_output_channels=3)
        return image, target
class MyDataset(Dataset):
    STRONG_AUG_CLASSES = {2, 1}  
    def __init__(self, Image, Annotation, indices=None, augment=False):
        self.image_dir      = Path(Image)
        self.annotation_dir = Path(Annotation)
        self.augment        = augment
        all_image_files = sorted(self.image_dir.glob("*"))
        if indices is not None:
            self.image_files = [all_image_files[i] for i in indices]
        else:
            self.image_files = all_image_files
        self.label_map = {
            "Latin"  : 1,
            "English": 1,
            "Telugu" : 2,
            "Hindi"  : 3,
            "Bangla" : 4
        }
        self.transform      = ToTensor()
        self.aug_normal     = Augment(strong=False)
        self.aug_strong     = Augment(strong=True)
        self.max_size = 800
    def __len__(self):
        return len(self.image_files)
    def _parse_annotation(self, image_path):
        """Parse an annotation file into (boxes list, labels list). Shared by
        __getitem__ and get_labels so both stay in sync."""
        annotation_path = self.annotation_dir / f"{image_path.stem}.txt"
        boxes  = []
        labels = []
        if not annotation_path.exists():
            return boxes, labels
        with open(annotation_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines:
            line = line.strip()
            if len(line) == 0:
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
                boxes.append([x_min, y_min, x_max, y_max])
                language = parts[9].strip()
                if language == "English":
                    language = "Latin"
                if language not in self.label_map:
                    continue
                labels.append(self.label_map[language])
            except Exception:
                continue
        return boxes, labels
    def get_labels(self, index):
        """Lightweight accessor: returns just the labels for an image without
        opening/decoding the image or resizing. Used for building sampler
        weights cheaply over the whole training set."""
        image_path = self.image_files[index]
        _, labels = self._parse_annotation(image_path)
        return {"labels": torch.tensor(labels, dtype=torch.int64)}

    def resize_image_and_boxes(self, image, target):
        w, h   = image.size
        scale  = min(self.max_size / w, self.max_size / h, 1.0)
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            image = image.resize((new_w, new_h), Image.BILINEAR)
            if len(target["boxes"]) > 0:
                target["boxes"] = target["boxes"] * scale
        return image, target

    def __getitem__(self, index):
        image_path = self.image_files[index]
        image      = Image.open(image_path).convert("RGB")

        boxes, labels = self._parse_annotation(image_path)
        if len(boxes) == 0:
            boxes  = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes  = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels}
        image, target = self.resize_image_and_boxes(image, target)
        image = self.transform(image)
        if self.augment and len(target["boxes"]) > 0:
            unique_labels = set(labels.tolist()) if len(labels) > 0 else set()
            use_strong    = bool(unique_labels & self.STRONG_AUG_CLASSES)

            if use_strong:
                image, target = self.aug_strong(image, target)
            else:
                image, target = self.aug_normal(image, target)

        return image, target

def collate_fn(batch):
    return tuple(zip(*batch))