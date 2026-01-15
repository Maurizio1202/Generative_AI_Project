import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class SimpleCelebA(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, 'img_align_celeba/')
        self.attr_path = os.path.join(root_dir, 'list_attr_celeba.txt')
        self.transform = transform
        
        if not os.path.exists(self.img_dir) or not os.path.exists(self.attr_path):
            raise RuntimeError(f"Verifica i percorsi! Immagini o attributi non trovati in {root_dir}")

        self.img_names = []
        self.attributes = []

        with open(self.attr_path, 'r') as f:
            lines = f.readlines()
            for line in lines[2:]:
                parts = line.split()
                if not parts: continue
                self.img_names.append(parts[0])
                attr_values = [float(x) for x in parts[1:]]
                self.attributes.append(attr_values)

        self.attributes = torch.tensor(self.attributes, dtype=torch.float32)
        self.attributes = (self.attributes + 1) // 2 

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_names[idx])
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, self.attributes[idx]

def get_transform():
    return transforms.Compose([
        transforms.Resize(64),
        transforms.RandomResizedCrop(64, scale=(0.85, 1.0), ratio=(1.0, 1.0)), 
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
