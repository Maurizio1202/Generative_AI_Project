# -*- coding: utf-8 -*-
import os
import torch
import matplotlib.pyplot as plt
import config as cfg
from data import get_dataloader
from model_vq import VQVAE

RESULTS_DIR = os.path.join(cfg.BASE_FOLDER, 'test_results')
CHECKPOINT_DIR = os.path.join(cfg.BASE_FOLDER, 'checkpoints')

def get_label_str(l):
    return f"{int(l[0])}{int(l[1])}{int(l[2])}"

def find_balanced_batch(data_iter):
    """Cerca nel dataset 8 esempi rappresentativi delle diverse combinazioni."""
    target_combinations = [
        "111", "101", "110", "100", # Uomini
        "011", "001", "010", "000"  # Donne
    ]
    found_images = {}
    
    while len(found_images) < 8:
        try:
            images, attrs = next(data_iter)
        except StopIteration:
            if len(found_images) < 8:
                raise RuntimeError("Dataset finito durante la ricerca.")
            break
            
        labels_batch = attrs[:, [20, 31, 39]].float()
        
        for i in range(len(images)):
            lab_str = get_label_str(labels_batch[i])
            if lab_str in target_combinations and lab_str not in found_images:
                found_images[lab_str] = (images[i], labels_batch[i])
                if len(found_images) == 8: break
    
    # Ordiniamo per consistenza visiva nella griglia
    img_list = []
    lbl_list = []
    for target in target_combinations:
        if target in found_images:
            img_list.append(found_images[target][0])
            lbl_list.append(found_images[target][1])
            
    return torch.stack(img_list).to(cfg.DEVICE), torch.stack(lbl_list).to(cfg.DEVICE)

def save_reconstruction_test(model, images, labels, save_dir, index):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    model.eval()
    with torch.no_grad():
        recon, _ = model(images, labels)
        
        plt.figure(figsize=(16, 8))
        num_imgs = len(images)
        
        for i in range(num_imgs):
            ax = plt.subplot(2, 4, i + 1)
            img = recon[i].cpu().permute(1, 2, 0)
            plt.imshow(img)
            plt.axis('off')
            
            l = labels[i]
            gender = "M" if l[0] == 1 else "F"
            smile = "Smile" if l[1] == 1 else "No"
            age = "Young" if l[2] == 1 else "Old"
            ax.set_title(f"{gender}, {smile}, {age}", fontsize=12)
        
        plt.suptitle(f'Test Set {index}: Reconstruction', fontsize=16)
        
        filename = f"test_results_{index}.png"
        save_path = os.path.join(save_dir, filename)
        
        plt.savefig(save_path)
        plt.close()
        print(f"Risultato salvato in: {save_path}")

if __name__ == "__main__":
    
    print(f"Avvio Test Multiplo (x5). Output in: {RESULTS_DIR}")

    dataloader, _ = get_dataloader()
    if dataloader is None:
        raise RuntimeError("Dataloader fallito.")
    
    # Iteratore unico per evitare ripetizioni tra i set
    data_iter = iter(dataloader)

    model = VQVAE(cfg.NUM_EMBEDDINGS, cfg.EMBEDDING_DIM, cfg.COMMITMENT_COST, num_labels=3).to(cfg.DEVICE)

    if os.path.exists(CHECKPOINT_DIR):
        available_files = [
            f for f in os.listdir(CHECKPOINT_DIR) 
            if f.endswith('.pth') and f.startswith('cvqvae_')
        ]
        
        if available_files:
            available_files.sort(key=lambda x: int(x.split('_')[-1].replace('.pth', '')))
            last_ckpt = available_files[-1]
            full_path = os.path.join(CHECKPOINT_DIR, last_ckpt)
            print(f"Caricamento pesi da: {full_path}")
            
            state_dict = torch.load(full_path, map_location=cfg.DEVICE)
            model.load_state_dict(state_dict)
        else:
            raise RuntimeError(f"Nessun checkpoint 'cvqvae' trovato in {CHECKPOINT_DIR}.")
    else:
        raise RuntimeError(f"Cartella checkpoints non trovata: {CHECKPOINT_DIR}")

    print("Inizio generazione di 5 immagini di test...")
    
    for i in range(1, 6):
        print(f"--- Elaborazione Set {i}/5 ---")
        try:
            fixed_images, fixed_labels = find_balanced_batch(data_iter)
            save_reconstruction_test(model, fixed_images, fixed_labels, RESULTS_DIR, index=i)
        except RuntimeError as e:
            print(f"Interrotto al set {i}: {e}")
            break

    print("Test completato.")