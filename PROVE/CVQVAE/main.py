import os
import sys
import torch
import matplotlib.pyplot as plt
import config as cfg
from data import get_dataloader
from model_vq import VQVAE
from train_vq import training_epoch_vq

# --- SETUP CARTELLE ---
RESULTS_FOLDER = os.path.join(cfg.BASE_FOLDER, 'results')
CHECKPOINTS_FOLDER = os.path.join(cfg.BASE_FOLDER, 'checkpoints')

FIXED_IMAGES = []
FIXED_LABELS = []

def get_label_str(l):
    """Helper per convertire tensore label in stringa"""
    return f"{int(l[0])}{int(l[1])}{int(l[2])}"

def setup_smart_fixed_batch(dataloader):
    """
    Cerca nel dataset finche' non trova un esempio per ognuna delle 8 combinazioni.
    """
    global FIXED_IMAGES, FIXED_LABELS
    
    target_combinations = [
        "111", "101", "110", "100", # Uomini
        "011", "001", "010", "000"  # Donne
    ]
    found_images = {}
    
    iterator = iter(dataloader)
    
    while len(found_images) < 8:
        try:
            images, attrs = next(iterator)
        except StopIteration:
            print("ATTENZIONE: Finito il dataset senza trovare tutte le combinazioni!")
            break
            
        labels_batch = attrs[:, [20, 31, 39]].float()
        
        for i in range(len(images)):
            lab_str = get_label_str(labels_batch[i])
            if lab_str in target_combinations and lab_str not in found_images:
                found_images[lab_str] = (images[i], labels_batch[i])
                if len(found_images) == 8: break
    
    img_list = []
    lbl_list = []
    for target in target_combinations:
        if target in found_images:
            img_list.append(found_images[target][0])
            lbl_list.append(found_images[target][1])
            
    FIXED_IMAGES = torch.stack(img_list).to(cfg.DEVICE)
    FIXED_LABELS = torch.stack(lbl_list).to(cfg.DEVICE)
    print(f"Batch fisso intelligente creato con {len(FIXED_IMAGES)} immagini variegate.")

def save_snapshot(model, epoch, save_dir):
    model.eval()
    with torch.no_grad():
        recon, _ = model(FIXED_IMAGES, FIXED_LABELS)
        
        plt.figure(figsize=(12, 6))
        num_imgs = len(FIXED_IMAGES)
        for i in range(num_imgs):
            ax = plt.subplot(2, 4, i + 1)
            img = recon[i].cpu().permute(1, 2, 0)
            plt.imshow(img)
            plt.axis('off')
            
            l = FIXED_LABELS[i]
            gender = "M" if l[0] == 1 else "F"
            smile = "Smiling" if l[1] == 1 else "Not smiling"
            age = "Young" if l[2] == 1 else "Old"
            ax.set_title(f"{gender}, {smile}, {age}", fontsize=8)
        
        plt.suptitle(f'Epoch {epoch} - CVQ-VAE Conditional Reconstruction')
        save_path = os.path.join(save_dir, f'epoch_{epoch}.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Snapshot salvato: {save_path}")

# --- MAIN ---
if __name__ == "__main__":
    
    for folder in [RESULTS_FOLDER, CHECKPOINTS_FOLDER]:
        if not os.path.exists(folder):
            os.makedirs(folder)

    sys.stdout = open(os.path.join(cfg.BASE_FOLDER, 'out.txt'), 'w')
    print(f"Avvio CVQ-VAE (Condizionale). Output in: {cfg.BASE_FOLDER}/")

    dataloader, dataset = get_dataloader()
    if dataloader is None:
        sys.stdout.close()
        raise RuntimeError("Dataloader fallito.")

    setup_smart_fixed_batch(dataloader)

    model = VQVAE(cfg.NUM_EMBEDDINGS, cfg.EMBEDDING_DIM, cfg.COMMITMENT_COST, num_labels=3).to(cfg.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)

    print(f"Modello CVQ-VAE pronto. Training per {cfg.EPOCHS} epoche con configurazione High-Res.")

    for i in range(cfg.EPOCHS):
        epoch_idx = i + 1 
        print(f"--- Epoch {epoch_idx}/{cfg.EPOCHS} ---")
        
        avg_loss = training_epoch_vq(model, optimizer, dataloader, epoch_idx, cfg.EPOCHS)
        print(f"Epoch {epoch_idx} completata. Avg Loss: {avg_loss:.5f}")
        
        save_name = os.path.join(CHECKPOINTS_FOLDER, f'cvqvae_epoch_{epoch_idx}.pth')
        torch.save(model.state_dict(), save_name)
        
        try:
            save_snapshot(model, epoch_idx, save_dir=RESULTS_FOLDER)
        except Exception as e:
            print(f"Errore snapshot: {e}")
        
        sys.stdout.flush()

    print("\n--- FINE SCRIPT CVQ-VAE ---")
    sys.stdout.close()