from collections import Counter
from dataset import MyDataset

dataset = MyDataset(
    Image="DATASET/final_dataset/Images",
    Annotation="DATASET/final_dataset/ANNOTATIONS"
)

counts = Counter()

CLASS_NAMES = {
    1: "Latin/English",
    2: "Telugu",
    3: "Hindi",
    4: "Bangla"
}

for i in range(len(dataset)):
    _, target = dataset[i]
    for label in target["labels"].tolist():
        counts[label] += 1

print("\nLabels per class\n")

total = 0
for k in sorted(CLASS_NAMES):
    print(f"{CLASS_NAMES[k]:15}: {counts[k]}")
    total += counts[k]

print(f"\nTotal labels: {total}")