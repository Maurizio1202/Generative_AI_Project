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
LEARNING_RATE = 1e-4
BATCH_SIZE = 64
BATCHES_PER_EPOCH = 1000  
CHECKPOINT_FOLDER = checkpoint_base('mamba_celeba_v1')

print(f'Device: {DEVICE}')

model = MambaModel().to(device=DEVICE)
print(f'Model size: {parameter_count(model)/(1024*1024) : .5}M')

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

cpm = CheckpointManager(CHECKPOINT_FOLDER, kept_checkpoints=3)
epoch_count = 0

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
    dt = time.time() - cpm.get_last_save_time()
    if force or dt >= 600:
        cpm.save_checkpoint(state)
        print('Checkpoint saved')

# --- CONFIGURAZIONE PATH ---
# Deve puntare alla cartella che contiene 'img_align_celeba' e i CSV
dataset_path = './data/celeba' 

print(f"Caricamento dati da: {dataset_path}")
train_loader = get_celeba_loader(BATCH_SIZE, root_folder=dataset_path)
progress = ProgressIndicator(BATCHES_PER_EPOCH)

def training_epoch():
    global epoch_count
    progress.start_new_epoch(epoch_count)
    
    iterator = iter(train_loader)
    
    for i in range(BATCHES_PER_EPOCH):
        try:
            # Ora attributes contiene già solo [Male, Smiling, Young] grazie al custom dataset
            images, attributes = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            images, attributes = next(iterator)

        images = images.to(DEVICE)
        attributes = attributes.to(DEVICE) # (B, 3)
        
        # Converti immagini in patch
        patches = image_to_patches(images).to(DEVICE) # (B, 256, 48)
        
        optimizer.zero_grad()
        
        # Forward pass
        predicted_patches = model(patches, attributes)
        
        loss = loss_function(predicted_patches, patches)
        
        loss.backward()
        optimizer.step()
        
        progress.update(images.shape[0], loss.item())
        save_checkpoint()
        
    epoch_count += 1

def main():
    epochs = 50 
    if len(sys.argv) > 1:
        epochs = int(sys.argv[1])
        
    model.train()
    for i in range(epochs):
        training_epoch()
    
    save_checkpoint(True)

if __name__ == '__main__':
    main()