import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import CelebA, get_transform
from model import CVAE
from utils import save_reconstructions, get_attributes_batch
from config import CHECKPOINT_DIR, RESULTS_DIR, ROOT_DIR, DEVICE, BATCH_SIZE, LR_CVAE, EPOCHS_CVAE, NUM_WORKERS, CVAE_PATH

def vae_loss_function(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

def train_cvae():

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    dataset = CelebA(ROOT_DIR, get_transform())
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    
    model = CVAE().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_CVAE)

    print(f"Inizio addestramento su {DEVICE} per {EPOCHS_CVAE} epoche...")

    for epoch in range(EPOCHS_CVAE):
        model.train()
        total_loss = 0.0
        
        for i, (x, target) in enumerate(loader):
            optimizer.zero_grad()
            
            x = x.to(DEVICE)
            cond = get_attributes_batch(target).to(DEVICE)
            
            recon, mu, logvar = model(x, cond)
            loss = vae_loss_function(recon, x, mu, logvar)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(loader.dataset)
        print(f"Epoch [{epoch+1}/{EPOCHS_CVAE}] - Average Loss: {avg_loss:.4f}")

        save_reconstructions(model, loader, DEVICE, epoch + 1, RESULTS_DIR)
        
        if (epoch + 1) % 20 == 0:
            checkpoint_name = f"cvae_epoch_{epoch+1}.pt"
            checkpoint_path = os.path.join(CHECKPOINT_DIR, checkpoint_name)
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Checkpoint salvato: {checkpoint_path}")

        torch.save(model.state_dict(), CVAE_PATH)

if __name__ == "__main__":
    train_cvae()