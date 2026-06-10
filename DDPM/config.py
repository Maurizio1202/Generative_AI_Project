import torch
import os

# Configurazioni generali 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.backends.mps.is_available():
    DEVICE = 'mps'
CHECKPOINT_PATH = "DDPM/checkpoints/ddpm_celeba_last.pt" 
OUTPUT_DIR = "DDPM/generated_samples"
ROOT_DIR = '/home/pfoggia/GenerativeAI/CELEBA/celeba'
CHECKPOINT_DIR = "DDPM/checkpoints"
RESULTS_DIR = "DDPM/results"
LOG_FILE = "DDPM/output.txt"
LATEST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "ddpm_celeba_last.pt")
BEST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "ddpm_celeba_best.pt")

# Parametri
EPOCHS = 200
BATCH_SIZE = 256
NUM_WORKERS = 8
LR = 2e-4
EMA_DECAY = 0.9999 
NUM_STEPS = 1000     
DDIM_STEPS = 200      
IMAGE_SHAPE = (3, 64, 64)
ATTR_INDICES = [20, 31, 39]
GUIDANCE_SCALE = 2.0  
RESCALE_PHI = 0.6     
NUM_VARIATIONS = 4
COND_SHAPE = (3,)