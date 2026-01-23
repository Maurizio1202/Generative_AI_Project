import torch
import os
from torchvision.utils import save_image
import config
from modules import ConditionalUNet, VAE
from diffusion import Diffusion

def generate(male=1, smiling=1, young=1, num_samples=4):
    """
    Genera immagini basate sugli attributi specificati e le salva su disco.
    """
    device = config.DEVICE
    
    # --------------------------
    # 1. Caricamento Modelli
    # --------------------------
    
    # VAE (Stage 1) - Serve per decodificare il latente in pixel
    vae = VAE().to(device)
    if os.path.exists(config.VAE_WEIGHTS_PATH):
        # weights_only=True risolve il FutureWarning di sicurezza
        vae.load_state_dict(torch.load(config.VAE_WEIGHTS_PATH, map_location=device, weights_only=True))
    else:
        print(f"Errore: Pesi VAE non trovati in {config.VAE_WEIGHTS_PATH}")
        return
    vae.eval()
    
    # Diffusion U-Net (Stage 2) - Serve per generare il latente dal rumore
    model = ConditionalUNet().to(device)
    if os.path.exists(config.DIFFUSION_WEIGHTS_PATH):
        model.load_state_dict(torch.load(config.DIFFUSION_WEIGHTS_PATH, map_location=device, weights_only=True))
    else:
        print(f"Errore: Pesi Diffusion non trovati in {config.DIFFUSION_WEIGHTS_PATH}")
        return
    model.eval()
    
    # Inizializza la classe con la logica matematica della diffusione
    diffusion = Diffusion(device=device)

    # --------------------------
    # 2. Preparazione Input
    # --------------------------
    
    # Crea il tensore delle etichette: [Male, Smiling, Young]
    # Esempio: [1, 0, 1] -> Maschio, Non Sorridente, Giovane
    labels = torch.tensor([[male, smiling, young]]).float().to(device)
    
    # Replica le etichette per il numero di immagini che vogliamo generare (batch)
    labels = labels.repeat(num_samples, 1)

    print(f"Generazione in corso: Maschio={male}, Sorriso={smiling}, Giovane={young}...")
    
    # --------------------------
    # 3. Processo di Generazione
    # --------------------------
    
    # A. Campionamento (Reverse Diffusion) nello Spazio Latente
    # Parte dal rumore puro e arriva a un latente strutturato
    # Usa la Classifier-Free Guidance (cfg_scale) definita in config
    z = diffusion.sample(model, n=num_samples, labels=labels, cfg_scale=config.GUIDANCE_SCALE)
    
    # B. Inverse Latent Scaling (CRUCIALE)
    # Riporta la varianza dei latenti al range che il decoder si aspetta
    z = z / config.LATENT_SCALE_FACTOR
    
    # C. Decodifica VAE (Latente -> Pixel)
    with torch.no_grad():
        images = vae.decode(z)
    
    # D. Post-processing
    # Le immagini escono dal VAE/Tanh nel range [-1, 1]. Le portiamo a [0, 1].
    images = (images.clamp(-1, 1) + 1) / 2 
    
    # --------------------------
    # 4. Salvataggio
    # --------------------------
    
    # Crea la directory se non esiste
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Nome file descrittivo: es. Male1_Smile0_Young1.png
    filename = f"Male{male}_Smile{smiling}_Young{young}.png"
    save_path = os.path.join(config.OUTPUT_DIR, filename)
    
    # Salva la griglia di immagini
    save_image(images, save_path, nrow=int(num_samples**0.5))
    
    print(f"--> Salvato: {save_path}")

if __name__ == "__main__":
    print(f"Inizio sessione di generazione. Output in: {os.path.abspath(config.OUTPUT_DIR)}")
    
    # Elenco di tutte le combinazioni booleane possibili (2^3 = 8)
    combinations = [
        # (Male, Smiling, Young)
        (1, 1, 1), # Uomo Giovane Sorridente
        (1, 0, 1), # Uomo Giovane Serio
        (1, 1, 0), # Uomo Anziano Sorridente
        (1, 0, 0), # Uomo Anziano Serio
        (0, 1, 1), # Donna Giovane Sorridente
        (0, 0, 1), # Donna Giovane Seria
        (0, 1, 0), # Donna Anziana Sorridente
        (0, 0, 0)  # Donna Anziana Seria
    ]

    for m, s, y in combinations:
        generate(male=m, smiling=s, young=y, num_samples=4)
        
    print("\nTutte le generazioni completate.")