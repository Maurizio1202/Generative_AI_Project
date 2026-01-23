import torch
import os

# Configurazioni generali
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.backends.mps.is_available():
    DEVICE = 'mps'

# Percorsi
CHECKPOINT_DIR = "CVAE/checkpoints"
RESULTS_DIR = "CVAE/results"
OUTPUT_DIR = "CVAE/generated_samples"
ROOT_DIR = '/home/pfoggia/GenerativeAI/CELEBA/celeba'

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

CVAE_PATH = os.path.join(CHECKPOINT_DIR, "cvae_latest.pt")

# Parametri Modello
IMAGE_SIZE = 64
HIDDEN_SIZE = 1024
LATENT_SIZE = 128
NUM_CLASSES = 3

# Parametri Training
BATCH_SIZE = 128
LR_CVAE = 1e-4
EPOCHS_CVAE = 100       
NUM_WORKERS = 8

# Indici CelebA: Male (20), Smiling (31), Young (39)
ATTR_INDICES = [20, 31, 39]