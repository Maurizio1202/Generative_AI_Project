import torch
import os

# Configuraziono generali
BASE_DIR = "ACGAN"
DATASET_ROOT = "/home/pfoggia/GenerativeAI/CELEBA/celeba"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if torch.backends.mps.is_available():
    DEVICE = 'mps'

# Parametri
BATCH_SIZE = 128
NUM_WORKERS = 4
LR = 0.0001
BETA1 = 0.0
BETA2 = 0.9
LAMBDA_GP = 10 # Coefficiente per Gradient Penalty
LATENT_SIZE = 128
N_ATTRIBUTES = 3