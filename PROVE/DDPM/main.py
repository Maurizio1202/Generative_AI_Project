import os
import sys
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR # Assicurati di usare questo se l'hai cambiato

# Importa i tuoi moduli (assicurati che model.py abbia la versione aggiornata "Network")
from dataset import SimpleCelebA, get_transform
from model import Network 
from utils import CosineNoiseSchedule, training_epoch, save_results, EMA

# --- CONFIGURAZIONE ---
ROOT_DIR = '/home/pfoggia/GenerativeAI/CELEBA/celeba'
CHECKPOINT_DIR = "DDPM/checkpoints"
RESULTS_DIR = "DDPM/results"
LOG_FILE = "DDPM/output.txt"

# Definizione path per il checkpoint di ripristino
LATEST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "ddpm_celeba_last.pt")
BEST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "ddpm_celeba_best.pt")

L = 1000
EPOCHS = 200
BATCH_SIZE = 256
LR = 2e-4
EMA_DECAY = 0.9999 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    f_log = open(LOG_FILE, 'a') # MODIFICA: 'a' (append) invece di 'w' per non cancellare il log precedente
    sys.stdout = f_log
    sys.stderr = f_log

    print(f"\n🚀 Avvio script (o ripresa) su dispositivo: {DEVICE}", flush=True)

    # 1. Dataset e Dataloader
    transform = get_transform()
    try:
        training_set = SimpleCelebA(root_dir=ROOT_DIR, transform=transform)
        training_loader = DataLoader(
            training_set, 
            batch_size=BATCH_SIZE, 
            shuffle=True, 
            num_workers=8,
            pin_memory=True 
        )
        print(f"Dataset caricato: {len(training_set)} immagini.", flush=True)
    except Exception as e:
        print(f"Errore caricamento dataset: {e}", flush=True)
        return

    # 2. Inizializzazione Componenti
    # Nota: Assicurati che Network() qui sia la versione "Pro" che hai in model.py
    model = Network(time_dim=256, base_channels=128).to(DEVICE) 
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler() # Per Mixed Precision
    
    # IMPORTANTE: Inizializza EMA prima del load, poi sovrascrivi se c'è checkpoint
    ema = EMA(model, decay=EMA_DECAY) 
    
    # Usa CosineNoiseSchedule come deciso
    noise_schedule = CosineNoiseSchedule(L, device=DEVICE)

    start_epoch = 0
    best_loss = float('inf')

    # --- 3. LOGICA DI RIPRISTINO (RESUME) ---
    if os.path.exists(LATEST_CHECKPOINT_PATH):
        print(f"🔄 Trovato checkpoint precedente: {LATEST_CHECKPOINT_PATH}", flush=True)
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
            best_loss = checkpoint.get('best_loss', float('inf'))
            
            print(f"✅ Ripristino completato! Si riparte dall'epoca {start_epoch + 1}", flush=True)
        except Exception as e:
            print(f"❌ Errore nel caricamento del checkpoint (file corrotto?): {e}", flush=True)
            print("⚠️ Si riparte da zero.", flush=True)
    else:
        print("🆕 Nessun checkpoint trovato, inizio training da zero.", flush=True)

    # --- 4. Training Loop ---
    for epoch in range(start_epoch, EPOCHS):
        avg_loss = training_epoch(
            dataloader=training_loader, 
            model=model, 
            optimizer=optimizer, 
            ema=ema, 
            noise_schedule=noise_schedule, 
            device=DEVICE, 
            L=L, 
            epoch=epoch,
            file_log=f_log,
            scaler=scaler
        )
        
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Salvataggio Immagini di preview
        save_results(ema.model, noise_schedule, DEVICE, L, epoch, RESULTS_DIR)
        
        # --- 5. SALVATAGGIO CHECKPOINT ---
        
        # Stato da salvare
        checkpoint_state = {
            'epoch': epoch + 1, # Prossima epoca da eseguire
            'model_state_dict': model.state_dict(),
            'ema_model_state_dict': ema.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'loss': avg_loss,
            'best_loss': best_loss # Ci portiamo dietro la miglior loss storica
        }

        # A) Salvataggio "Last" (Sovrascrivi sempre questo file)
        # Questo è quello che SLURM ricaricherà se cade
        torch.save(checkpoint_state, LATEST_CHECKPOINT_PATH)
        
        # B) Salvataggio "Best" (Solo se migliora)
        if avg_loss < best_loss:
            best_loss = avg_loss
            # Aggiorna il best_loss nello stato prima di salvare
            checkpoint_state['best_loss'] = best_loss 
            torch.save(checkpoint_state, BEST_CHECKPOINT_PATH)
            print(f"⭐ Nuovo miglior modello (EMA)! Loss: {avg_loss:.4f}", flush=True)

        # C) Salvataggio Periodico (Backup storico ogni 20 epoche)
        if (epoch + 1) % 20 == 0:
            hist_path = os.path.join(CHECKPOINT_DIR, f"ddpm_celeba_epoch_{epoch+1}.pt")
            torch.save(checkpoint_state, hist_path)
            
        print(f"✅ Fine Epoca {epoch+1}. Loss: {avg_loss:.4f} | LR: {current_lr:.2e}\n", flush=True)

    print("🏁 Addestramento Completato!", flush=True)
    f_log.close()

if __name__ == "__main__":
    main()
