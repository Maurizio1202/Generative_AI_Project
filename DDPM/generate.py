import torch
import matplotlib.pyplot as plt
import os
from model import Network
from utils import CosineNoiseSchedule, LinearNoiseSchedule, ddim_step
from config import DEVICE, CHECKPOINT_PATH, OUTPUT_DIR, IMAGE_SHAPE, NUM_STEPS, DDIM_STEPS, GUIDANCE_SCALE, RESCALE_PHI

def generate():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    model = Network().to(DEVICE)
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        if 'ema_model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['ema_model_state_dict'])
            print("Modello EMA caricato correttamente.")
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("Modello standard caricato (EMA non trovato).")
    except Exception as e:
        print(f"Errore caricamento checkpoint: {e}")
        return

    model.eval()
    noise_schedule = CosineNoiseSchedule(NUM_STEPS, device=DEVICE)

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
    
    label_keys = list(labels_map.keys())
    label_values = list(labels_map.values())
    batch_size = len(label_values)
    
    tau = list(range(0, NUM_STEPS, NUM_STEPS // DDIM_STEPS))
    
    print(f"Inizio generazione di 5 griglie...")

    for i in range(5):
        cond_batch = torch.tensor(label_values).float().to(DEVICE)
        cond0_batch = torch.zeros_like(cond_batch)
        
        z = torch.randn(batch_size, *IMAGE_SHAPE, device=DEVICE)
        
        with torch.no_grad():
            for kt in reversed(range(len(tau))):
                tau_curr = tau[kt]
                tau_prev = tau[kt-1] if kt > 0 else -1
                t = torch.tensor(tau_curr).view(1).expand(batch_size).to(DEVICE)

                with torch.amp.autocast('cuda'):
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

        z = (z + 1) / 2
        z = z.clamp(0, 1).cpu()

        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle(f"Generazione {i+1}", fontsize=16)
        
        for idx, ax in enumerate(axes.flat):
            ax.imshow(z[idx].permute(1, 2, 0))
            ax.set_title(label_keys[idx].replace("_", " "), fontsize=8)
            ax.axis('off')
        
        save_name = os.path.join(OUTPUT_DIR, f"grid_generation_{i+1}.png")
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        plt.savefig(save_name)
        plt.close()
        
        print(f"Salvato {save_name}")

    print(f"\nTutte le generazioni salvate in: {OUTPUT_DIR}")

if __name__ == "__main__":
    generate()
