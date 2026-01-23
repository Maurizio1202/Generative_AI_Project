import torch
import os

# Configurazioni generali
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.backends.mps.is_available():
    DEVICE = 'mps'

# Percorsi
CHECKPOINT_DIR = "VQVAE/checkpoints"
RESULTS_DIR = "VQVAE/results"
OUTPUT_DIR = "VQVAE/generated_samples"
LOG_FILE = "VQVAE/output.txt"
ROOT_DIR = '/home/pfoggia/GenerativeAI/CELEBA/celeba' # Percorso HPC come da traccia

# File pesi
VQVAE_PATH = os.path.join(CHECKPOINT_DIR, "vqvae.pt")
PIXELCNN_PATH = os.path.join(CHECKPOINT_DIR, "pixelcnn.pt")

# Parametri VQ-VAE
IMAGE_SHAPE = (3, 64, 64)
EMBEDDING_DIM = 64      # Dimensione vettori codebook (D)
NUM_EMBEDDINGS = 512    # Numero di vettori nel codebook (K)
COMMITMENT_BETA = 0.25  # Beta per commitment loss [cite: 261]
LATENT_DIM = 16         # Risoluzione latente (64x64 -> 16x16)

# Parametri Training
BATCH_SIZE = 128
NUM_WORKERS = 4
LR_VQVAE = 1e-3
LR_PIXELCNN = 1e-3
EPOCHS_VQVAE = 50       # Epoche per l'autoencoder
EPOCHS_PIXELCNN = 50    # Epoche per il prior

# Attributi
ATTR_INDICES = [20, 31, 39] # Male, Smiling, Young
NUM_CLASSES = 3