import torch

# --- PERCORSI ---
DATA_ROOT = '/home/pfoggia/GenerativeAI/CELEBA/celeba' 
CHECKPOINT_PATH = 'cvqvae_celeba.pth'
BASE_FOLDER = 'CVQVAE'

# --- PARAMETRI TRAIN ---
IMG_SIZE = 64
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-3

# --- PARAMETRI VQ-VAE (High Res) ---
NUM_EMBEDDINGS = 1024  
EMBEDDING_DIM = 128     
COMMITMENT_COST = 0.25

# --- PERFORMANCE ---
NUM_WORKERS = 8       
PIN_MEMORY = False

# --- DEVICE ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if torch.backends.mps.is_available():
    DEVICE = 'mps'

print(f"Configurazione CVQ-VAE caricata. Device: {DEVICE}")