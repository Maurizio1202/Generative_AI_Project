import torch
import matplotlib.pyplot as plt
import os
from model import CVAE
from config import OUTPUT_DIR, DEVICE, LATENT_SIZE, CVAE_PATH

def generate_images(model_path, attributes_list):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = CVAE().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    num_samples = len(attributes_list)
    
    for repetition in range(1,6):
        with torch.no_grad():
            z = torch.randn(num_samples, LATENT_SIZE).to(DEVICE)
            cond = torch.tensor(attributes_list, dtype=torch.float32).to(DEVICE)
            
            z_cond = model.fc3(z)
            z_cond = torch.cat((z_cond, cond), 1) 
            z_cond = model.fc4(z_cond)
            
            generated = model.decoder(z_cond)

        _, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()
        
        for i in range(num_samples):
            img = generated[i].cpu().permute(1, 2, 0).numpy()
            axes[i].imshow(img)
            axes[i].set_title(f"G, S, Y: {attributes_list[i]}")
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"test_result_{repetition}.png"))
        plt.close()
    print(f"Immagini salvate in {OUTPUT_DIR}")

if __name__ == "__main__":
    test_attributes = [
        [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
        [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]
    ]
    
    if os.path.exists(CVAE_PATH):
        generate_images(CVAE_PATH, test_attributes)
    else:
        print(f"Errore: Checkpoint non trovato in {CVAE_PATH}")