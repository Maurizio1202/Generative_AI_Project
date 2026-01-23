import os
import sys
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR 
from dataset import CelebA, get_transform
from model import Network 
from utils import CosineNoiseSchedule, training_epoch, save_results, EMA
from config import DEVICE, CHECKPOINT_DIR, RESULTS_DIR, LOG_FILE, ROOT_DIR, BATCH_SIZE, NUM_WORKERS, LR, EMA_DECAY, NUM_STEPS, EPOCHS, LATEST_CHECKPOINT_PATH

def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    f_log = open(LOG_FILE, 'a') 
    sys.stdout = f_log
    sys.stderr = f_log

    transform = get_transform()
    try:
        training_set = CelebA(root_dir=ROOT_DIR, transform=transform)
        training_loader = DataLoader(
            training_set, 
            batch_size=BATCH_SIZE, 
            shuffle=True, 
            num_workers=NUM_WORKERS,
            pin_memory=True 
        )
        print(f"Dataset caricato: {len(training_set)} immagini.", flush=True)
    except Exception as e:
        print(f"Errore caricamento dataset: {e}", flush=True)
        return

    model = Network(time_dim=256, base_channels=128).to(DEVICE) 
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda') 
    
    ema = EMA(model, decay=EMA_DECAY) 
    
    noise_schedule = CosineNoiseSchedule(NUM_STEPS, device=DEVICE)

    start_epoch = 0

    if os.path.exists(LATEST_CHECKPOINT_PATH):
        print(f"Trovato checkpoint precedente: {LATEST_CHECKPOINT_PATH}", flush=True)
        try:
            checkpoint = torch.load(LATEST_CHECKPOINT_PATH, map_location=DEVICE)
            
            # Carica stati
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            ema.model.load_state_dict(checkpoint['ema_model_state_dict'])
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            
            # Ripristina epoca e loss
            start_epoch = checkpoint['epoch']
            
            print(f"Ripristino completato.", flush=True)
        except Exception as e:
            print(f"Errore nel caricamento del checkpoin: {e}", flush=True)
    else:
        print("Nessun checkpoint trovato.", flush=True)

    for epoch in range(start_epoch, EPOCHS):
        avg_loss = training_epoch(
            dataloader=training_loader, 
            model=model, 
            optimizer=optimizer, 
            ema=ema, 
            noise_schedule=noise_schedule, 
            device=DEVICE, 
            L=NUM_STEPS, 
            epoch=epoch,
            file_log=f_log,
            scaler=scaler
        )
        
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        save_results(ema.model, noise_schedule, DEVICE, NUM_STEPS, epoch, RESULTS_DIR)
        
        checkpoint_state = {
            'epoch': epoch + 1, 
            'model_state_dict': model.state_dict(),
            'ema_model_state_dict': ema.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'loss': avg_loss
        }

        torch.save(checkpoint_state, LATEST_CHECKPOINT_PATH)

        if (epoch + 1) % 20 == 0:
            hist_path = os.path.join(CHECKPOINT_DIR, f"ddpm_celeba_epoch_{epoch+1}.pt")
            torch.save(checkpoint_state, hist_path)
            
        print(f"Fine Epoca {epoch+1}. Loss: {avg_loss:.4f} | LR: {current_lr:.2e}\n", flush=True)

    print("Addestramento completato.", flush=True)
    f_log.close()

if __name__ == "__main__":
    main()
