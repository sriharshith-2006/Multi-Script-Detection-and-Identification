import torch
from pathlib import Path
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from torchvision.transforms import ToTensor
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
class MyDataset(Dataset):
    def __init__(self,Image,Annotation):
        self.image=Path(Image)
        self.annotation=Path(Annotation)
        self.image_files=sorted(self.image.glob('*'))
        self.label_map={
            'Latin':1,'English':1,'Telugu':2,'Hindi':3,'Bangla':4
        }
        self.transform=ToTensor()
    def __len__(self):
        return len(self.image_files)
    def __getitem__(self, index):
        image_path=self.image_files[index]
        image=Image.open(image_path).convert("RGB")
        annotation_path=self.annotation/f"{image_path.stem}.txt"
        print(annotation_path)
        with open(annotation_path,'r',encoding='utf-8') as f:
            lines=f.readlines()
        boxes=[]
        labels=[]
        for line in lines:
            line=line.strip()
            parts=line.split(',')
            x_coords=list(map(int,[parts[1],parts[3],parts[5],parts[7]]))
            y_coords=list(map(int,[parts[2],parts[4],parts[6],parts[8]]))
            x_min=min(x_coords)
            x_max=max(x_coords)
            y_min=min(y_coords)
            y_max=max(y_coords)
            boxes.append([x_min,y_min,x_max,y_max])
            language=parts[9]
            labels.append(self.label_map[language])
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        
        image=self.transform(image)
        target={
        "boxes": boxes,
        "labels": labels
        }
        return image,target
def collate_fn(batch):
    return tuple(zip(*batch))
if __name__ == "__main__":

    dataset = MyDataset(
        Image="DATASET/clean_dataset/Images",
        Annotation="DATASET/clean_dataset/ANNOTATIONS"
    )
    print("Dataset Size :", len(dataset))
    image, target = dataset[0]
    print("\nImage Shape :", image.shape)
    print("\nBoxes :")
    print(target["boxes"])
    print("\nLabels :")
    print(target["labels"])
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate_fn
    )
    print("\nTesting DataLoader\n")
    for images, targets in loader:
        print("Batch Size :", len(images))
        print("First Image Shape :", images[0].shape)
        print("First Target :")
        print(targets[0])
        break
