from collections import Counter
from dataset import MyDataset

dataset = MyDataset(Image='DATASET/final_dataset/Images', Annotation='DATASET/final_dataset/ANNOTATIONS')

counts = Counter()

for i in range(len(dataset)):
    _, target = dataset[i]
    labels = target["labels"].tolist()

    for label in labels:
        counts[label] += 1

CLASS_NAMES = {
    1: "Latin/English",
    2: "Telugu",
    3: "Hindi",
    4: "Bangla"
}

print("\nLabels in Dataset\n")

total = 0
for label in sorted(CLASS_NAMES):
    c = counts[label]
    total += c
    print(f"{CLASS_NAMES[label]:15}: {c}")

print(f"\nTotal labels: {total}")