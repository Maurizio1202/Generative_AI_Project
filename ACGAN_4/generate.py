import torch
import matplotlib.pyplot as plt
import os
from torch import nn
from models import Generator

LATENT_SIZE = 128
N_ATTRIBUTES = 3

file_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(file_path)

print(f"Nuova Working Directory impostata: {os.getcwd()}")

def save_results(gen_model, device, epoch, results_dir):
    if not os.path.exists(results_dir):
        os.makedirs(results_dir, exist_ok=True)
        print(f"Cartella '{results_dir}' creata con successo.")

    gen_model.eval()
    with torch.no_grad():
        conditions = torch.tensor([
            [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
            [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
        ]).float().to(device)
        
        noise = torch.randn(8, LATENT_SIZE, device=device)
        fake = gen_model(noise, conditions)
        fake = (fake + 1) / 2 
        
        fig = plt.figure(figsize=(15, 6))
        for i in range(8):
            plt.subplot(2, 4, i+1)
            plt.imshow(fake[i].cpu().permute(1, 2, 0))
            label_str = f"{'M' if conditions[i,0] else 'F'}, {'Smile' if conditions[i,1] else 'No'}, {'Young' if conditions[i,2] else 'Old'}"
            plt.title(label_str)
            plt.axis('off')
        
        # Nome file dinamico con l'indice epoch
        filename = f"test_results_{epoch}.png"
        save_path = os.path.join(results_dir, filename)
        plt.savefig(save_path)
        plt.close(fig)
        print(f"Risultato salvato: {save_path}")
    
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
g_model = Generator().to(device)

checkpoint_path = os.path.join('checkpoints', 'gen_last.pth')

if os.path.exists(checkpoint_path):
    state_dict = torch.load(checkpoint_path, map_location=device)
    g_model.load_state_dict(state_dict)
    g_model.eval()
    print(f"Pesi caricati correttamente da: {checkpoint_path}")
else:
    print(f"ERRORE: Il file {checkpoint_path} non esiste.")

for i in range(1, 6):
    save_results(g_model, device, epoch=i, results_dir='test_results')