import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataset import MyDataset
LABELS = {
    1: "Latin",
    2: "Telugu",
    3: "Hindi",
    4: "Bangla"
}


def visualize_augmentations(dataset, index=0, num_samples=6):
    """
    Displays multiple augmented versions of the same image.
    """

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i in range(num_samples):

        # Calling dataset[index] each time applies random augmentation
        image, target = dataset[index]

        image = image.permute(1, 2, 0).cpu().numpy()

        axes[i].imshow(image)
        axes[i].set_title(f"Augmentation {i+1}")
        axes[i].axis("off")

        for box, label in zip(target["boxes"], target["labels"]):

            x1, y1, x2, y2 = box.tolist()

            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor="red",
                facecolor="none"
            )

            axes[i].add_patch(rect)

            axes[i].text(
                x1,
                y1 - 5,
                LABELS[int(label)],
                color="yellow",
                fontsize=8,
                bbox=dict(facecolor="black", alpha=0.6)
            )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    IMAGE_DIR = "../DATASET/final_dataset/Images"
    ANNOTATION_DIR = "../DATASET/final_dataset/ANNOTATIONS"
  
    dataset = MyDataset(
        Image=IMAGE_DIR,
        Annotation=ANNOTATION_DIR,
        augment=True      # IMPORTANT
    )
    print("Number of images:", len(dataset))
    print("Image directory:", IMAGE_DIR)
    # Change this index to visualize different images
    visualize_augmentations(dataset, index=0, num_samples=6)