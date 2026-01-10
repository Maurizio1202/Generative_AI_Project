import torch
import config
from modules import ConditionalUNet, VAE
from diffusion import Diffusion
import matplotlib.pyplot as plt
import torchvision

def generate(male=1, smiling=1, young=1, num_samples=4):
    device = config.DEVICE
    
    # Carica Modelli
    vae = VAE().to(device)
    vae.load_state_dict(torch.load(config.VAE_WEIGHTS_PATH, map_location=device))
    vae.eval()
    
    model = ConditionalUNet().to(device)
    model.load_state_dict(torch.load(config.DIFFUSION_WEIGHTS_PATH, map_location=device))
    model.eval()
    
    diffusion = Diffusion(device=device)

    # Prepara Labels
    labels = torch.tensor([[male, smiling, young]]).float().to(device)
    labels = labels.repeat(num_samples, 1)

    print(f"Generating: Male={male}, Smiling={smiling}, Young={young}")
    
    # 1. Campionamento nello Spazio Latente
    # Il metodo sample() in diffusion.py deve gestire CFG
    z = diffusion.sample(model, n=num_samples, labels=labels, cfg_scale=config.GUIDANCE_SCALE)
    
    # 2. INVERSE LATENT SCALING
    z = z / config.LATENT_SCALE_FACTOR
    
    # 3. Decodifica VAE
    with torch.no_grad():
        images = vae.decode(z)
    
    # Visualizzazione
    images = (images.clamp(-1, 1) + 1) / 2 # [-1,1] -> [0,1]
    grid = torchvision.utils.make_grid(images, nrow=num_samples)
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    # Machio, Sorridente, Giovane
    generate(male=1, smiling=1, young=1)
    # Maschio, non sorridente, giovane
    generate(male=1, smiling=0, young=1)
    # Maschio, sorridente, anziano
    generate(male=1, smiling=1, young=0)
    # Maschio, non sorridente, anziano
    generate(male=1, smiling=0, young=0)
    # Femmina, sorridente, giovane
    generate(male=0, smiling=1, young=1)
    # Femmina, non sorridente, giovane
    generate(male=0, smiling=0, young=1)
    # Femmina, sorridente, anziana
    generate(male=0, smiling=1, young=0)
    # Femmina, non sorridente, anziana
    generate(male=0, smiling=0, young=0)