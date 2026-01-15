import torch
import torch.nn.functional as F
import config as cfg

def training_epoch_vq(model, optimizer, dataloader, current_epoch, total_epochs):
    model.train()
    total_loss = 0.0
    total_recon = 0.0
    total_vq = 0.0
    num_batches = 0
    
    for x, attrs in dataloader: 
        x = x.to(cfg.DEVICE)
        attrs = attrs.to(cfg.DEVICE)
        
        # Estrazione Labels: Male(20), Smiling(31), Young(39)
        labels = attrs[:, [20, 31, 39]].float()
        
        optimizer.zero_grad()
        
        recon, vq_loss = model(x, labels)
        
        recon_loss = F.mse_loss(recon, x)
        loss = recon_loss + vq_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_vq += vq_loss.item()
        num_batches += 1
        
        if num_batches % 500 == 0:
            print(f"   Batch {num_batches} | Loss: {loss.item():.4f} | Recon: {recon_loss.item():.4f} | VQ: {vq_loss.item():.4f}")

    dataset_len = len(dataloader) 
    return total_loss / dataset_len