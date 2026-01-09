import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# CONFIGURAZIONE IMMAGINE E PATCH
IMAGE_SIZE = 64
PATCH_SIZE = 4
CHANNELS = 3

# Dimensione in input al modello: 3 canali * 4px * 4px = 48 valori
PATCH_DIM = CHANNELS * PATCH_SIZE * PATCH_SIZE 
# Lunghezza della sequenza: (64 / 4)^2 = 256 patch
SEQ_LENGTH = (IMAGE_SIZE // PATCH_SIZE) ** 2

def get_celeba_loader(batch_size, root_folder='./data', download=False):
    """
    Crea il DataLoader per CelebA.
    Esegue: CenterCrop(178) -> Resize(64x64) -> Normalize(-1, 1)
    """
    transform = transforms.Compose([
        transforms.CenterCrop(178),               # Ritaglia il volto centrale
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), # Ridimensiona a 64x64
        transforms.ToTensor(),                    # [0, 1]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # [-1, 1]
    ])

    if not os.path.exists(root_folder) and not download:
        print(f"ATTENZIONE: Cartella {root_folder} non trovata.")

    # target_type='attr' è fondamentale per avere le etichette (Male, Smiling, etc)
    try:
        dataset = datasets.CelebA(root=root_folder, split='train', target_type='attr', download=download, transform=transform)
    except Exception as e:
        print(f"Errore caricamento dataset: {e}")
        print("Suggerimento: Se sei in locale, prova a mettere download=True in train.py")
        raise e

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)
    return loader

def image_to_patches(images):
    """
    Converte un batch di immagini (B, 3, 64, 64) in sequenze (B, 256, 48).
    """
    B, C, H, W = images.shape
    # Estrae i patch usando unfold
    patches = images.unfold(2, PATCH_SIZE, PATCH_SIZE).unfold(3, PATCH_SIZE, PATCH_SIZE)
    # Riordina le dimensioni: (B, Canali, Righe_Patch, Colonne_Patch, H_Patch, W_Patch)
    patches = patches.contiguous().view(B, C, -1, PATCH_SIZE, PATCH_SIZE)
    # Permuta per mettere i canali nell'ultima dimensione insieme ai pixel
    patches = patches.permute(0, 2, 1, 3, 4).contiguous()
    # Appiattisce: (B, Num_Patches, Pixel_per_Patch)
    patches = patches.view(B, -1, C * PATCH_SIZE * PATCH_SIZE)
    return patches

def patches_to_image(patches):
    """
    Converte sequenze (B, 256, 48) in immagini (B, 3, 64, 64).
    Utile per salvare i risultati della generazione.
    """
    B, L, D = patches.shape
    H = W = IMAGE_SIZE
    # Ricostruisce la griglia 
    patches = patches.view(B, H // PATCH_SIZE, W // PATCH_SIZE, CHANNELS, PATCH_SIZE, PATCH_SIZE)
    patches = patches.permute(0, 3, 1, 4, 2, 5).contiguous()
    image = patches.view(B, CHANNELS, H, W)
    return image