import torch

# Percorsi e Hardware
DATASET_PATH = '/home/pfoggia/GenerativeAI/CELEBA/celeba'  # Modifica con il tuo percorso
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VAE_WEIGHTS_PATH = "./LDM/checkpoint_vae/vae_best.pth"
DIFFUSION_WEIGHTS_PATH = "./LDM/checkpoint_diffusion/diffusion_best.pth"
OUTPUT_DIR = "./LDM/generated_results"

# Dimensioni Immagine
IMAGE_SIZE = 64
CHANNELS = 3

# Dimensioni Latenti (Compressione f=4 -> 64/4 = 16)
LATENT_SIZE = 16
LATENT_CHANNELS = 4 

# Scaling Factor (Critico per LDM: mantiene la varianza dei latenti vicina a 1)
# Valore standard derivato empiricamente o calcolato sul dataset (simile a Stable Diffusion)
LATENT_SCALE_FACTOR = 0.18215 

# Iperparametri Training
BATCH_SIZE = 64
NUM_WORKERS = 4
VAE_LR = 1e-3        # Learning rate per VAE
DIFFUSION_LR = 3e-4  # Learning rate per U-Net
EPOCHS_VAE = 50      # Stage 1
EPOCHS_DIFFUSION = 100 # Stage 2 (richiede più tempo)

# Condizionamento (CelebA Attributes)
ATTR_INDICES = [20, 31, 39] # Male, Smiling, Young [cite: 31-33]
NUM_CLASSES = 3
DROPOUT_PROB = 0.1   # Per Classifier-Free Guidance
GUIDANCE_SCALE = 4.0 # Forza del condizionamento in generazione


