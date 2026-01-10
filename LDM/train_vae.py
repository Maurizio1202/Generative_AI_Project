import torch
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm
import config
import dataset
from modules import VAE

def loss_function(recon_x, x, mu, logvar):
    # Reconstruction Loss (MSE o L1)
    MSE = F.mse_loss(recon_x, x, reduction='sum')
    # KL Divergence: misura quanto la distribuzione latente differisce da una Normale(0,1)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    # Peso KLD (beta) spesso molto piccolo per evitare posterior collapse in early training
    return MSE + 0.00001 * KLD 

def train_vae():
    dataloader = dataset.get_dataloader()
    vae = VAE().to(config.DEVICE)
    optimizer = optim.Adam(vae.parameters(), lr=config.VAE_LR)
    
    print("Inizio Training Stage 1: VAE...")
    
    for epoch in range(config.EPOCHS_VAE):
        vae.train()
        total_loss = 0
        pbar = tqdm(dataloader)
        
        for images, _ in pbar:
            images = images.to(config.DEVICE)
            
            recon, mu, logvar = vae(images)
            loss = loss_function(recon, images, mu, logvar)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item()/images.shape[0])
            
        print(f"Epoch {epoch+1} Loss: {total_loss / len(dataloader.dataset)}")
        
        # Salva checkpoint
        torch.save(vae.state_dict(), config.VAE_WEIGHTS_PATH)

if __name__ == "__main__":
    train_vae()