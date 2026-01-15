import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import config as cfg

class SimpleCelebA(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, 'img_align_celeba')
        self.attr_path = os.path.join(root_dir, 'list_attr_celeba.txt')
        self.transform = transform
        
        if not os.path.exists(self.img_dir):
            raise RuntimeError(f"ERRORE: Non trovo la cartella '{self.img_dir}'.")
            
        if not os.path.exists(self.attr_path):
            raise RuntimeError(f"ERRORE: Non trovo il file '{self.attr_path}'.")

        print("Caricamento attributi da TXT in corso...")
        
        self.img_names = []
        self.attributes = []

        try:
            with open(self.attr_path, 'r') as f:
                lines = f.readlines()
                
                # Saltiamo header (2 righe)
                data_lines = lines[2:]
                
                print(f"Letto file TXT. Totale righe: {len(data_lines)}")
                
                for line in data_lines:
                    parts = line.split()
                    
                    if len(parts) < 41: 
                        continue
                        
                    self.img_names.append(parts[0])
                    attr_values = [float(x) for x in parts[1:]]
                    self.attributes.append(attr_values)

            self.attributes = torch.tensor(self.attributes, dtype=torch.float32)

            # Mapping valori: -1 diventa 0
            self.attributes = (self.attributes + 1) // 2
            
            print(f"Dataset caricato! {len(self.img_names)} immagini.")
            
        except Exception as e:
            raise RuntimeError(f"Errore lettura TXT: {e}")

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            # Fallback ricorsivo se manca l'immagine
            return self.__getitem__((idx + 1) % len(self))

        if self.transform:
            image = self.transform(image)

        attr = self.attributes[idx]
        return image, attr

def get_dataloader():
    transform = transforms.Compose([
        transforms.Resize(cfg.IMG_SIZE),
        transforms.CenterCrop(cfg.IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])

    try:
        training_set = SimpleCelebA(root_dir=cfg.DATA_ROOT, transform=transform)
        
        training_loader = DataLoader(
            training_set, 
            batch_size=cfg.BATCH_SIZE, 
            shuffle=True,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY
        )
        
        return training_loader, training_set
    except Exception as e:
        print(f"\nErrore caricamento dati: {e}")
        return None, None