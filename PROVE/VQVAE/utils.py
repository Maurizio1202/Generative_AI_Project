import torch
import os
import matplotlib.pyplot as plt
import numpy as np
from config import ATTR_INDICES

def save_reconstructions(model, dataloader, device, epoch, save_dir):
    model.eval()
    images, _ = next(iter(dataloader))
    images = images[:8].to(device)
    
    with torch.no_grad():
        recons, _, _ = model(images)
    
    # Denormalize
    images = (images + 1) / 2
    recons = (recons + 1) / 2
    
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    for i in range(8):
        # Original
        axes[0, i].imshow(images[i].cpu().permute(1, 2, 0).clamp(0, 1))
        axes[0, i].axis('off')
        axes[0, i].set_title("Orig")
        
        # Recon
        axes[1, i].imshow(recons[i].cpu().permute(1, 2, 0).clamp(0, 1))
        axes[1, i].axis('off')
        axes[1, i].set_title("Recon")
        
    plt.suptitle(f"Epoch {epoch}")
    plt.savefig(os.path.join(save_dir, f"recon_epoch_{epoch}.png"))
    plt.close()

def get_attributes_batch(all_attrs):
    """Estrae solo i 3 attributi richiesti"""
    return all_attrs[:, ATTR_INDICES].float()