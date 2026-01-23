import torch
import os
import matplotlib.pyplot as plt
from config import ATTR_INDICES

def get_attributes_batch(target):
    return target[:, ATTR_INDICES].float()

def save_reconstructions(model, dataloader, device, epoch, save_dir):
    model.eval()
    images, attrs = next(iter(dataloader))
    
    x = images[:8].to(device)
    cond = get_attributes_batch(attrs[:8]).to(device)
    
    with torch.no_grad():
        recons, _, _ = model(x, cond)
    
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    for i in range(8):
        axes[0, i].imshow(x[i].cpu().permute(1, 2, 0))
        axes[0, i].axis('off')
        axes[1, i].imshow(recons[i].cpu().permute(1, 2, 0))
        axes[1, i].axis('off')
        
    plt.suptitle(f"Reconstruction Epoch {epoch}")
    plt.savefig(os.path.join(save_dir, f"recon_epoch_{epoch}.png"))
    plt.close()