import os
import torch

DEVICE = 'cuda' if os.getenv('USE_CUDA', '1') == '1' and torch.cuda.is_available() else 'cpu'
HOME_DIRECTORY = os.getenv('HOME', '.')
CHECKPOINT_DIRECTORY = os.getenv('CHECKPOINT_DIRECTORY', None)

if not CHECKPOINT_DIRECTORY:
    # Crea una cartella checkpoints se non esiste
    CHECKPOINT_DIRECTORY = os.path.join(HOME_DIRECTORY, './mamba/checkpoints')

def checkpoint_base(name):
    if not os.path.exists(CHECKPOINT_DIRECTORY):
        os.makedirs(CHECKPOINT_DIRECTORY, exist_ok=True)
    return os.path.join(CHECKPOINT_DIRECTORY, name)