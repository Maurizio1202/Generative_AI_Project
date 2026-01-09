import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import pandas as pd

# CONFIGURAZIONE IMMAGINE E PATCH
IMAGE_SIZE = 64
PATCH_SIZE = 4
CHANNELS = 3

# Dimensione in input al modello: 3 canali * 4px * 4px = 48 valori
PATCH_DIM = CHANNELS * PATCH_SIZE * PATCH_SIZE 
# Lunghezza della sequenza: (64 / 4)^2 = 256 patch
SEQ_LENGTH = (IMAGE_SIZE // PATCH_SIZE) ** 2

class CustomCelebADataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        root_dir: cartella che contiene 'img_align_celeba' e 'list_attr_celeba.csv'
                  Nel tuo caso: './data/celeba'
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Percorsi
        self.img_dir = os.path.join(root_dir, 'img_align_celeba')
        self.attr_path = os.path.join(root_dir, 'list_attr_celeba.csv')
        
        # Controllo esistenza file
        if not os.path.exists(self.attr_path):
            raise FileNotFoundError(f"Non trovo il file attributi in: {self.attr_path}")
        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Non trovo la cartella immagini in: {self.img_dir}")

        # Caricamento CSV
        # I CSV di Kaggle di solito hanno 'image_id' come nome file
        self.attr_df = pd.read_csv(self.attr_path)
        
        # Mappiamo i nomi delle colonne se necessario
        # A volte si chiama 'image_id', a volte 'File_Name'. Controlliamo la prima colonna.
        self.filename_col = self.attr_df.columns[0] 

    def __len__(self):
        return len(self.attr_df)

    def __getitem__(self, idx):
        # Nome file immagine
        img_name = self.attr_df.iloc[idx][self.filename_col]
        img_path = os.path.join(self.img_dir, img_name)
        
        # Carica Immagine
        try:
            image = Image.open(img_path).convert('RGB')
        except (OSError, FileNotFoundError):
            # Se un'immagine è corrotta o manca, ne prende un'altra a caso (sicurezza)
            return self.__getitem__((idx + 1) % len(self))

        if self.transform:
            image = self.transform(image)

        # Estrai attributi: Male, Smiling, Young
        # Nel CSV originale CelebA i valori sono -1 e 1. 
        # Li convertiamo in 0 e 1 per il modello.
        # Colonne tipiche: 'Male', 'Smiling', 'Young'
        
        attr_dict = self.attr_df.iloc[idx]
        
        # Funzione helper per convertire -1 in 0
        def get_attr(name):
            val = attr_dict[name]
            return 1.0 if val == 1 else 0.0

        male = get_attr('Male')
        smiling = get_attr('Smiling')
        young = get_attr('Young')
        
        # Restituisce tensore attributi (3,)
        attributes = torch.tensor([male, smiling, young], dtype=torch.float32)

        return image, attributes

def get_celeba_loader(batch_size, root_folder='./data/celeba'):
    """
    Crea il DataLoader usando il Dataset Custom.
    """
    transform = transforms.Compose([
        transforms.CenterCrop(178),               # Ritaglia il volto centrale
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), # Ridimensiona a 64x64
        transforms.ToTensor(),                    # [0, 1]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # [-1, 1]
    ])

    dataset = CustomCelebADataset(root_dir=root_folder, transform=transform)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0) # pin_memory=True se hai GPU
    print(f"Dataset CelebA caricato con {len(dataset)} immagini.")
    return loader

def image_to_patches(images):
    """
    Converte un batch di immagini (B, 3, 64, 64) in sequenze (B, 256, 48).
    """
    B, C, H, W = images.shape
    patches = images.unfold(2, PATCH_SIZE, PATCH_SIZE).unfold(3, PATCH_SIZE, PATCH_SIZE)
    patches = patches.contiguous().view(B, C, -1, PATCH_SIZE, PATCH_SIZE)
    patches = patches.permute(0, 2, 1, 3, 4).contiguous()
    patches = patches.view(B, -1, C * PATCH_SIZE * PATCH_SIZE)
    return patches

def patches_to_image(patches):
    """
    Converte sequenze (B, 256, 48) in immagini (B, 3, 64, 64).
    """
    B, L, D = patches.shape
    H = W = IMAGE_SIZE
    patches = patches.view(B, H // PATCH_SIZE, W // PATCH_SIZE, CHANNELS, PATCH_SIZE, PATCH_SIZE)
    patches = patches.permute(0, 3, 1, 4, 2, 5).contiguous()
    image = patches.view(B, CHANNELS, H, W)
    return image