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
import datetime

# IPERPARAMETRI
LEARNING_RATE = 1e-4
BATCH_SIZE = 64
BATCHES_PER_EPOCH = 1000  
CHECKPOINT_FOLDER = checkpoint_base('mamba_celeba_v1')
PRINT_EVERY_N_BATCHES = 50  # Stampa un aggiornamento ogni 50 batch

print("-" * 50)
print(f"AVVIO TRAINING MAMBA SU CELEBA")
print(f"Device: {DEVICE}")
print(f"Checkpoint Folder: {CHECKPOINT_FOLDER}")
print(f"Learning Rate: {LEARNING_RATE}")
print(f"Batch Size: {BATCH_SIZE}")
print("-" * 50)

model = MambaModel().to(device=DEVICE)
model_params = parameter_count(model)
print(f'Model size: {model_params:,} parameters ({model_params/(1024*1024):.2f} MB)')

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

cpm = CheckpointManager(CHECKPOINT_FOLDER, kept_checkpoints=3)
epoch_count = 0

state = cpm.load_last_checkpoint(map_location='cpu')
if state:
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    epoch_count = state['epoch_count']
    print(f'--> Ripristinato checkpoint: Epoca {epoch_count}')
else:
    print("--> Nessun checkpoint trovato, inizio da zero.")

def save_checkpoint(force=False):
    state = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch_count': epoch_count
    }
    dt = time.time() - cpm.get_last_save_time()
    if force or dt >= 600: # Salva ogni 10 min
        cpm.save_checkpoint(state)
        print(f'[SAVED] Checkpoint salvato correttamente (Time: {datetime.datetime.now().strftime("%H:%M:%S")})')

# --- CONFIGURAZIONE PATH ---
dataset_path = './data/celeba' 

print(f"Caricamento DataLoader da: {dataset_path}...")
train_loader = get_celeba_loader(BATCH_SIZE, root_folder=dataset_path)
print("DataLoader pronto.")
print("-" * 50)

progress = ProgressIndicator(BATCHES_PER_EPOCH)

def training_epoch():
    global epoch_count
    print(f"\n>>> INIZIO EPOCA {epoch_count}")
    start_time = time.time()
    
    progress.start_new_epoch(epoch_count)
    iterator = iter(train_loader)
    
    epoch_loss_sum = 0.0
    
    for i in range(BATCHES_PER_EPOCH):
        try:
            images, attributes = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            images, attributes = next(iterator)

        images = images.to(DEVICE)
        attributes = attributes.to(DEVICE) 
        
        patches = image_to_patches(images).to(DEVICE)
        
        optimizer.zero_grad()
        
        predicted_patches = model(patches, attributes)
        loss = loss_function(predicted_patches, patches)
        
        loss.backward()
        optimizer.step()
        
        # Statistiche
        loss_val = loss.item()
        epoch_loss_sum += loss_val
        progress.update(images.shape[0], loss_val)
        
        # --- STAMPA AGGIUNTIVA ---
        if (i + 1) % PRINT_EVERY_N_BATCHES == 0:
            avg_loss = epoch_loss_sum / (i + 1)
            print(f"   [Epoch {epoch_count}][Batch {i+1}/{BATCHES_PER_EPOCH}] Current Loss: {loss_val:.6f} | Avg Loss: {avg_loss:.6f}")

        save_checkpoint()
        
    duration = time.time() - start_time
    print(f"<<< FINE EPOCA {epoch_count} completata in {duration:.1f} secondi. Avg Loss: {epoch_loss_sum/BATCHES_PER_EPOCH:.6f}")
    epoch_count += 1

def main():
    epochs = 50 
    if len(sys.argv) > 1:
        epochs = int(sys.argv[1])
        
    model.train()
    for i in range(epochs):
        training_epoch()
    
    print("Training completato. Salvataggio finale...")
    save_checkpoint(True)

if __name__ == '__main__':
    main()