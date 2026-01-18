import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import CelebA, get_transform
from model import VQVAE, ConditionalPixelCNN
from utils import save_reconstructions, get_attributes_batch
from config import *
import tqdm

def train_vqvae():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    transform = get_transform()
    dataset = CelebA(root_dir=ROOT_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)

    model = VQVAE().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_VQVAE)

    print("--- Inizio Training VQ-VAE (Stage 1/2) ---")

    for epoch in range(EPOCHS_VQVAE):
        model.train()
        total_recon_loss = 0
        total_vq_loss = 0

        loop = tqdm(enumerate(loader), total=len(loader), leave=True)
        loop.set_description(f"VQ-VAE Epoch [{epoch+1}/{EPOCHS_VQVAE}]")

        for batch_idx, (images, _) in enumerate(loop):
            images = images.to(DEVICE)
            
            optimizer.zero_grad()
            x_recon, vq_loss, _ = model(images)
            
            # Reconstruction Loss (MSE)
            recon_loss = F.mse_loss(x_recon, images)
            
            # Loss Totale: Recon + VQ + Commitment (già in vq_loss) [cite: 264]
            loss = recon_loss + vq_loss
            loss.backward()
            optimizer.step()

            total_recon_loss += recon_loss.item()
            total_vq_loss += vq_loss.item()
            
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx} | Recon: {recon_loss.item():.4f} | VQ: {vq_loss.item():.4f}")

        avg_loss = (total_recon_loss + total_vq_loss) / len(loader)
        print(f"===> Fine Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")
        
        torch.save(model.state_dict(), VQVAE_PATH)
        print("Checkpoint VQ-VAE salvato.")    
            
        if (epoch + 1) % 5 == 0:
            save_reconstructions(model, loader, DEVICE, epoch+1, RESULTS_DIR)

    return model

def train_pixelcnn(vqvae_model):
    print("\n--- Inizio Training PixelCNN Prior (Stage 2/2) ---")
    
    transform = get_transform()
    dataset = CelebA(root_dir=ROOT_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    
    vqvae_model.eval() # Congela VQVAE
    pixelcnn = ConditionalPixelCNN().to(DEVICE)
    optimizer = torch.optim.Adam(pixelcnn.parameters(), lr=LR_PIXELCNN)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(EPOCHS_PIXELCNN):
        pixelcnn.train()
        total_loss = 0

        loop = tqdm(enumerate(loader), total=len(loader), leave=True)
        loop.set_description(f"PixelCNN Epoch [{epoch+1}/{EPOCHS_PIXELCNN}]")
        
        for batch_idx, (images, attrs) in enumerate(loop):
            images = images.to(DEVICE)
            cond = get_attributes_batch(attrs).to(DEVICE)
            
            with torch.no_grad():
                # Otteniamo gli indici discreti dal VQ-VAE (z_e -> quantizzazione -> indici)
                z_e = vqvae_model._encoder(images)
                z_e = vqvae_model._pre_vq_conv(z_e)
                _, _, indices = vqvae_model._vq_vae(z_e)
                # indices è [Batch*H*W, 1], reshape a [Batch, H, W]
                indices = indices.view(images.shape[0], LATENT_DIM, LATENT_DIM)
            
            optimizer.zero_grad()
            # PixelCNN predice logits
            output = pixelcnn(indices, cond) # [Batch, Num_Embeddings, H, W]
            
            loss = criterion(output, indices)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f"PixelCNN Epoch {epoch+1} | Batch {batch_idx} | Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        print(f"===> Fine PixelCNN Epoch {epoch+1} | Loss: {avg_loss:.4f}")

        torch.save(pixelcnn.state_dict(), PIXELCNN_PATH)
        print("Checkpoint PixelCNN salvato.")    

if __name__ == "__main__":
    # Fase 1: Train VQ-VAE (o carica se esiste)
    vqvae = VQVAE().to(DEVICE)
    if os.path.exists(VQVAE_PATH):
        print(f"Caricamento VQ-VAE da {VQVAE_PATH}")
        vqvae.load_state_dict(torch.load(VQVAE_PATH, map_location=DEVICE))
    else:
        vqvae = train_vqvae()
    
    # Fase 2: Train PixelCNN
    if not os.path.exists(PIXELCNN_PATH):
        train_pixelcnn(vqvae)
    else:
        print("PixelCNN già addestrato.")