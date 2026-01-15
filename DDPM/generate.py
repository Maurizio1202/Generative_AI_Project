import torch
import matplotlib.pyplot as plt
import os
from model import Network
from utils import CosineNoiseSchedule, LinearNoiseSchedule, ddim_step

# --- CONFIGURAZIONE ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_PATH = "DDPM/checkpoints/ddpm_celeba_last.pt" 
OUTPUT_DIR = "DDPM/generated_samples"
NUM_STEPS = 1000      # L usato in training
DDIM_STEPS = 200      # Passi di campionamento
IMAGE_SHAPE = (3, 64, 64)

# Parametri di generazione
GUIDANCE_SCALE = 2.0  
RESCALE_PHI = 0.6     
NUM_VARIATIONS = 4

def generate():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Carica il Modello
    print(f"🔄 Caricamento modello da {CHECKPOINT_PATH}...")
    model = Network().to(DEVICE)
    
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        if 'ema_model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['ema_model_state_dict'])
            print("✅ Modello EMA caricato correttamente.")
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("⚠️ Modello standard caricato (EMA non trovato).")
    except Exception as e:
        print(f"❌ Errore caricamento checkpoint: {e}")
        return

    model.eval()
    # Assicurati di usare la stessa Schedule del training (Linear o Cosine)
    noise_schedule = CosineNoiseSchedule(NUM_STEPS, device=DEVICE)

    # 2. Definisci le Condizioni (Labels)
    labels_map = {
        "Donna_Seria_Giovane":  [-1, -1,  1],
        "Donna_Sorriso_Giovane":[-1,  1,  1],
        "Uomo_Serio_Anziano":   [ 1, -1, -1],
        "Uomo_Sorriso_Giovane": [ 1,  1,  1],
        "Donna_Seria_Anziana":  [-1, -1, -1],
        "Donna_Sorriso_Anziana":[-1,  1, -1],
        "Uomo_Sorriso_Anziano": [ 1,  1, -1],
        "Uomo_Serio_Giovane":   [ 1, -1,  1]
    }
    
    # Sequenza temporale per DDIM
    tau = list(range(0, NUM_STEPS, NUM_STEPS // DDIM_STEPS))
    
    print(f"🚀 Inizio generazione massiva ({NUM_VARIATIONS} variazioni per {len(labels_map)} prompt)...")

    # --- MODIFICA: Ciclo su ogni singola etichetta ---
    for label_name, label_values in labels_map.items():
        print(f"🎨 Generazione in corso: {label_name}...", end=" ", flush=True)
        
        # Creiamo un batch di 4 copie della STESSA condizione
        # label_values è es: [-1, -1, 1]
        # cond_batch diventa: [[-1, -1, 1], [-1, -1, 1], [-1, -1, 1], [-1, -1, 1]]
        cond_batch = torch.tensor([label_values] * NUM_VARIATIONS).float().to(DEVICE)
        cond0_batch = torch.zeros_like(cond_batch)
        
        # Rumore iniziale diverso per ogni variazione
        z = torch.randn(NUM_VARIATIONS, *IMAGE_SHAPE, device=DEVICE)
        
        # Loop di Generazione DDIM per questo batch
        with torch.no_grad():
            for kt in reversed(range(len(tau))):
                tau_curr = tau[kt]
                tau_prev = tau[kt-1] if kt > 0 else -1
                t = torch.tensor(tau_curr).view(1).expand(NUM_VARIATIONS).to(DEVICE)

                with torch.cuda.amp.autocast():
                    eps_cond = model(z, t, cond_batch)
                    eps_uncond = model(z, t, cond0_batch)
                
                diff = eps_cond - eps_uncond
                eps_cfg = eps_uncond + GUIDANCE_SCALE * diff

                if RESCALE_PHI > 0:
                    std_cond = eps_cond.std(dim=(1,2,3), keepdim=True)
                    std_cfg = eps_cfg.std(dim=(1,2,3), keepdim=True)
                    eps_rescaled = eps_cfg * (std_cond / (std_cfg + 1e-8))
                    eps_final = eps_rescaled * RESCALE_PHI + eps_cfg * (1 - RESCALE_PHI)
                else:
                    eps_final = eps_cfg

                z = ddim_step(z, eps_final, 0.0, tau_curr, tau_prev, noise_schedule)

        # Post-processing
        z = (z + 1) / 2
        z = z.clamp(0, 1).cpu()

        # --- MODIFICA: Salvataggio Griglia 2x2 ---
        fig, axes = plt.subplots(2, 2, figsize=(8, 8))
        fig.suptitle(label_name.replace("_", " "), fontsize=16)
        
        for i, ax in enumerate(axes.flat):
            ax.imshow(z[i].permute(1, 2, 0))
            ax.axis('off')
        
        save_name = os.path.join(OUTPUT_DIR, f"{label_name}.png")
        plt.tight_layout()
        plt.subplots_adjust(top=0.92) # Spazio per il titolo
        plt.savefig(save_name)
        plt.close()
        
        print("✅ Fatto.")

    print(f"\n✨ Tutte le immagini sono state salvate in: {OUTPUT_DIR}")

if __name__ == "__main__":
    generate()
