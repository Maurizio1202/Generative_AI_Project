import torch
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
import config
import os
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

        # Lettura manuale del file .txt (Formato CelebA)
        with open(self.attr_path, 'r') as f:
            lines = f.readlines()
            # La prima riga contiene il numero totale di immagini
            # La seconda riga contiene i nomi degli attributi
            # Dalla terza riga iniziano i dati
            for line in lines[2:]:
                parts = line.split()
                if not parts: continue
                self.img_names.append(parts[0])
                # Convertiamo i valori da stringhe a float (-1/1)
                attr_values = [float(x) for x in parts[1:]]
                self.attributes.append(attr_values)

        self.attributes = torch.tensor(self.attributes, dtype=torch.float32)
        self.attributes = (self.attributes + 1) // 2  # Trasforma da -1/1 a 0/1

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
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

def get_dataloader(split='train'):
    # Trasformazione fondamentale: da 178x218 a 64x64
    transform = transforms.Compose([
        transforms.CenterCrop(178), # Ritaglia il volto centrale
        transforms.Resize(config.IMAGE_SIZE), # Ridimensiona a 64x64
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Normalizza in [-1, 1]
    ])

    dataset = SimpleCelebA(
        root_dir=config.DATASET_PATH,
        transform=transform
    )

    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)
    return loader

def extract_attributes(attr_batch):
    """
    Estrae solo i 3 attributi richiesti: Male, Smiling, Young.
    attr_batch: tensore (batch, 40)
    Ritorna: tensore (batch, 3) float
    """
    selected = attr_batch[:, config.ATTR_INDICES]
    return selected.float() # Convertiamo 0/1 in float per la rete