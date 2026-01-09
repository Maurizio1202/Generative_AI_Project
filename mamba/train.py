import torch
from torch import nn
from config import DEVICE, checkpoint_base
from model import MambaModel, loss_function, parameter_count
from progress_indicator import ProgressIndicator
from checkpoint_manager import CheckpointManager
from data import get_celeba_loader, image_to_patches
import sys
import time
import os

# IPERPARAMETRI
LEARNING_RATE = 1e-4      # LR prudente
BATCH_SIZE = 64
BATCHES_PER_EPOCH = 1000  # Numero arbitrario per vedere log frequenti
CHECKPOINT_FOLDER = checkpoint_base('mamba_celeba_v1')

print(f'Device: {DEVICE}')

# Inizializzazione Modello
model = MambaModel().to(device=DEVICE)
print(f'Model size: {parameter_count(model)/(1024*1024) : .5}M')

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

cpm = CheckpointManager(CHECKPOINT_FOLDER, kept_checkpoints=3)
epoch_count = 0

# Caricamento Checkpoint
state = cpm.load_last_checkpoint(map_location='cpu')
if state:
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    epoch_count = state['epoch_count']
    print('Data loaded from previous checkpoint')

def save_checkpoint(force=False):
    state = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch_count': epoch_count
    }
    # Salva ogni 10 minuti o se forzato
    dt = time.time() - cpm.get_last_save_time()
    if force or dt >= 600:
        cpm.save_checkpoint(state)
        print('Checkpoint saved')

# Configurazione Dataset
# MODIFICA QUI IL PATH SE SEI SU HPC: '/home/p~fogg~ia/Generat~iveAI/CELEBA'
dataset_path = './data' 
if os.path.exists('/home/p~fogg~ia/Generat~iveAI/CELEBA'):
    dataset_path = '/home/p~fogg~ia/Generat~iveAI/CELEBA'
    download_flag = False
else:
    download_flag = True # Imposta a True se lo lanci sul tuo PC la prima volta

train_loader = get_celeba_loader(BATCH_SIZE, root_folder=dataset_path, download=download_flag)
progress = ProgressIndicator(BATCHES_PER_EPOCH)

def training_epoch():
    global epoch_count
    progress.start_new_epoch(epoch_count)
    
    iterator = iter(train_loader)
    
    for i in range(BATCHES_PER_EPOCH):
        try:
            images, all_attributes = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            images, all_attributes = next(iterator)

        images = images.to(DEVICE)
        
        # Indici CelebA: 20=Male, 31=Smiling, 39=Young
        attr_indices = torch.tensor([20, 31, 39])
        selected_attrs = all_attributes[:, attr_indices].float().to(DEVICE)
        
        # Converti immagini in patch
        patches = image_to_patches(images).to(DEVICE) # (B, 256, 48)
        
        optimizer.zero_grad()
        
        # Forward pass (Autoregressive training)
        predicted_patches = model(patches, selected_attrs)
        
        # Loss: quanto la patch predetta è simile a quella reale
        loss = loss_function(predicted_patches, patches)
        
        loss.backward()
        optimizer.step()
        
        progress.update(images.shape[0], loss.item())
        save_checkpoint()
        
    epoch_count += 1

def main():
    epochs = 50 # Mamba ha bisogno di tempo
    if len(sys.argv) > 1:
        epochs = int(sys.argv[1])
        
    model.train()
    for i in range(epochs):
        training_epoch()
    
    save_checkpoint(True)

if __name__ == '__main__':
    main()