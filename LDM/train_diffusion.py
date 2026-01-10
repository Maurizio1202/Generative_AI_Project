import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm
import config
import dataset
from modules import ConditionalUNet, VAE
from diffusion import Diffusion # (File diffusion.py rimane uguale a prima)
import numpy as np

def train_diffusion():
    dataloader = dataset.get_dataloader()
    
    # 1. Carica VAE e congela i pesi
    vae = VAE().to(config.DEVICE)
    if os.path.exists(config.VAE_WEIGHTS_PATH):
        vae.load_state_dict(torch.load(config.VAE_WEIGHTS_PATH, map_location=config.DEVICE, weights_only=True))
        print("VAE weights loaded.")
    else:
        raise FileNotFoundError("Devi prima eseguire train_vae.py!")
    
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    
    # 2. Inizializza Diffusion Model
    model = ConditionalUNet().to(config.DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=config.DIFFUSION_LR)
    mse = nn.MSELoss()
    diffusion = Diffusion(device=config.DEVICE)

    print("Inizio Training Stage 2: Latent Diffusion...")

    for epoch in range(config.EPOCHS_DIFFUSION):
        model.train()
        pbar = tqdm(dataloader)
        for images, attrs in pbar:
            images = images.to(config.DEVICE)
            labels = dataset.extract_attributes(attrs).to(config.DEVICE)
            
            # A. Codifica nello spazio latente (NO GRAD)
            with torch.no_grad():
                mu, logvar = vae.encode(images)
                # Campioniamo per robustezza (o usiamo mu dirett. è una scelta, sampling è meglio per LDM)
                z = vae.reparameterize(mu, logvar) 
                
                # B. LATENT SCALING (Cruciale!)
                # Moltiplichiamo per mantenere la varianza ~1
                z = z * config.LATENT_SCALE_FACTOR

            # C. Dropout Condizionamento (CFG)
            if np.random.random() < config.DROPOUT_PROB:
                labels = torch.zeros_like(labels).to(config.DEVICE)

            # D. Processo Diffusione Standard
            t = diffusion.sample_timesteps(images.shape[0])
            # Normalizzazione tempo
            t_input = t.float() / diffusion.noise_steps
            
            x_t, noise = diffusion.noise_images(z, t)
            
            # E. Predizione Rumore
            predicted_noise = model(x_t, t_input, labels)
            loss = mse(noise, predicted_noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix(MSE=loss.item())

        torch.save(model.state_dict(), config.DIFFUSION_WEIGHTS_PATH)
        print(f"Epoch {epoch+1} completata.")

import os
if __name__ == "__main__":
    train_diffusion()