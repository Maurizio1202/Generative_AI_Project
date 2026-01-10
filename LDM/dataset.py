import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import config

def get_dataloader(split='train'):
    # Trasformazione fondamentale: da 178x218 a 64x64
    transform = transforms.Compose([
        transforms.CenterCrop(178), # Ritaglia il volto centrale
        transforms.Resize(config.IMAGE_SIZE), # Ridimensiona a 64x64
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Normalizza in [-1, 1]
    ])

    dataset = datasets.CelebA(
        root=config.DATASET_PATH,
        split=split,
        target_type='attr',
        transform=transform,
        download=False # Imposta True se lo scarichi in locale
    )

    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2)
    return loader

def extract_attributes(attr_batch):
    """
    Estrae solo i 3 attributi richiesti: Male, Smiling, Young.
    attr_batch: tensore (batch, 40)
    Ritorna: tensore (batch, 3) float
    """
    selected = attr_batch[:, config.ATTR_INDICES]
    return selected.float() # Convertiamo 0/1 in float per la rete