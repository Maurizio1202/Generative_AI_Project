import os
import torch
from torch.utils.data import Dataset
from PIL import Image

class SimpleCelebA(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, 'img_align_celeba')
        self.attr_path = os.path.join(root_dir, 'list_attr_celeba.txt')
        self.transform = transform
        self.target_attributes = ['Male', 'Smiling', 'Young']
        
        with open(self.attr_path, 'r') as f:
            lines = f.readlines()
            all_attr_names = lines[1].split()
            target_indices = [all_attr_names.index(attr) for attr in self.target_attributes]
            self.data = []
            for line in lines[2:]:
                parts = line.split()
                if parts:
                    attrs = [1.0 if parts[idx + 1] == '1' else 0.0 for idx in target_indices]
                    self.data.append((parts[0], attrs))

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        name, attrs = self.data[idx]
        img = Image.open(os.path.join(self.img_dir, name)).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, torch.tensor(attrs, dtype=torch.float32)