from collections import Counter
from dataset import MyDataset

dataset = MyDataset(
    Image="DATASET/final_dataset/Images",
    Annotation="DATASET/final_dataset/ANNOTATIONS"
)

label_counts = Counter()      # total bounding boxes
image_counts = Counter()      # images containing each script

CLASS_NAMES = {
    1: "Latin/English",
    2: "Telugu",
    3: "Hindi",
    4: "Bangla"
}

for i in range(len(dataset)):
    _, target = dataset[i]

    labels = target["labels"].tolist()

    # Count every bounding box
    for label in labels:
        label_counts[label] += 1

    # Count images containing the class
    for label in set(labels):
        image_counts[label] += 1

print("\n==============================")
print("Bounding Boxes Per Script")
print("==============================")

total = 0
for label in sorted(CLASS_NAMES):
    c = label_counts[label]
    total += c
    print(f"{CLASS_NAMES[label]:15}: {c}")

print(f"\nTotal Boxes: {total}")

print("\n==============================")
print("Images Containing Each Script")
print("==============================")

for label in sorted(CLASS_NAMES):
    print(f"{CLASS_NAMES[label]:15}: {image_counts[label]}")