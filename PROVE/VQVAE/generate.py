import torch
import os
import matplotlib.pyplot as plt
import torch.nn.functional as F
from model import VQVAE, ConditionalPixelCNN
from config import *

def generate_samples():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load Models
    vqvae = VQVAE().to(DEVICE)
    vqvae.load_state_dict(torch.load(VQVAE_PATH, map_location=DEVICE))
    vqvae.eval()
    
    pixelcnn = ConditionalPixelCNN().to(DEVICE)
    pixelcnn.load_state_dict(torch.load(PIXELCNN_PATH, map_location=DEVICE))
    pixelcnn.eval()
    
    print("Modelli caricati. Inizio generazione...")
    
    labels_map = {
        "Donna_Seria_Giovane":  [-1, -1,  1], # 0, 0, 1
        "Donna_Sorriso_Giovane":[-1,  1,  1], # 0, 1, 1
        "Uomo_Serio_Anziano":   [ 1, -1, -1], # 1, 0, 0
        "Uomo_Sorriso_Giovane": [ 1,  1,  1], # 1, 1, 1
        "Donna_Seria_Anziana":  [-1, -1, -1], # 0, 0, 0
        "Donna_Sorriso_Anziana":[-1,  1, -1], # 0, 1, 0
        "Uomo_Sorriso_Anziano": [ 1,  1, -1], # 1, 1, 0
        "Uomo_Serio_Giovane":   [ 1, -1,  1]  # 1, 0, 1
    }
    
    # Trasformiamo i label -1/1 in 0/1 per coerenza col training
    for k, v in labels_map.items():
        labels_map[k] = [(x + 1) // 2 for x in v]

    for label_name, label_values in labels_map.items():
        print(f"Generando: {label_name}")
        
        # Batch di 4 immagini per variante
        cond = torch.tensor([label_values] * 4).float().to(DEVICE)
        
        # Generazione Autoregressiva degli indici latenti (16x16)
        # Si inizia con tela vuota (indici a caso o zeri, PixelCNN maschera comunque)
        indices = torch.zeros((4, LATENT_DIM, LATENT_DIM), dtype=torch.long).to(DEVICE)
        
        with torch.no_grad():
            for i in range(LATENT_DIM):
                for j in range(LATENT_DIM):
                    out = pixelcnn(indices, cond) # [B, K, H, W]
                    # Prendi logits per il pixel corrente (i, j)
                    logits = out[:, :, i, j]
                    # Campiona dalla softmax
                    probs = F.softmax(logits, dim=1)
                    sample = torch.multinomial(probs, 1).squeeze(1)
                    indices[:, i, j] = sample
            
            # Decodifica con VQ-VAE
            # Recupera embedding vectors dagli indici
            quantized = vqvae._vq_vae._embedding(indices).permute(0, 3, 1, 2) # [B, C, H, W]
            generated_imgs = vqvae._decoder(quantized)
            
            # Rescale e plot
            generated_imgs = (generated_imgs + 1) / 2
            generated_imgs = generated_imgs.clamp(0, 1).cpu()

            fig, axes = plt.subplots(2, 2, figsize=(8, 8))
            fig.suptitle(label_name.replace("_", " "), fontsize=16)
            
            for idx, ax in enumerate(axes.flat):
                ax.imshow(generated_imgs[idx].permute(1, 2, 0))
                ax.axis('off')
            
            save_name = os.path.join(OUTPUT_DIR, f"{label_name}.png")
            plt.tight_layout()
            plt.subplots_adjust(top=0.92)
            plt.savefig(save_name)
            plt.close()

    print(f"Tutte le generazioni salvate in {OUTPUT_DIR}")

if __name__ == "__main__":
    generate_samples()