import torch
from config import DEVICE, checkpoint_base
from model import MambaModel, parameter_count
from checkpoint_manager import CheckpointManager
from data import patches_to_image, SEQ_LENGTH
import sys
import os
from torchvision.utils import save_image

CHECKPOINT_FOLDER = checkpoint_base('mamba_celeba_v1')

print(f'Device: {DEVICE}')
model = MambaModel().to(device=DEVICE)
print(f'Model size: {parameter_count(model)/(1024*1024) : .5}M')

cpm = CheckpointManager(CHECKPOINT_FOLDER, kept_checkpoints=3)
state = cpm.load_last_checkpoint(map_location='cpu')

if state:
    model.load_state_dict(state['model'])
    print('Model loaded successfully')
else:
    print('WARNING: Using uninitialized model (random weights)')

def generate_face(male, smiling, young, filename='output.png'):
    model.eval()
    
    # Crea il vettore attributi
    # 1.0 = True, 0.0 = False
    attrs = torch.tensor([[float(male), float(smiling), float(young)]]).to(DEVICE)
    
    print(f"Generating face: Male={male}, Smiling={smiling}, Young={young}...")
    
    model.inference_start()
    
    generated_patches = []
    
    # 1. Primo step: diamo gli attributi, otteniamo la prima patch
    with torch.no_grad():
        current_patch = model.inference_step(None, attributes=attrs, first_step=True)
        generated_patches.append(current_patch)
        
        # 2. Loop per il resto della sequenza
        for i in range(SEQ_LENGTH - 1):
            # Passiamo la patch appena generata per ottenere la successiva
            current_patch = model.inference_step(current_patch)
            generated_patches.append(current_patch)
    
    # Concatena tutte le patch: (1, 256, 48)
    full_sequence = torch.cat(generated_patches, dim=1)
    
    # Ricostruisci immagine
    img = patches_to_image(full_sequence)
    
    # Denormalizza per salvare (da -1,1 a 0,1)
    img = (img + 1) / 2.0
    
    save_image(img, filename)
    print(f"Saved to {filename}")

def main():
    # Esempio di utilizzo: python generate.py 1 1 1 (Uomo, Sorridente, Giovane)
    if len(sys.argv) > 3:
        m = int(sys.argv[1])
        s = int(sys.argv[2])
        y = int(sys.argv[3])
        generate_face(m, s, y, f'face_m{m}_s{s}_y{y}.png')
    else:
        print("Usage: generate all the combinations of attributes")
        print("Example generating 8 variations:")
        generate_face(1, 1, 1, 'man_smiling_young.png')
        generate_face(1, 1, 0, 'man_smiling_old.png')
        generate_face(1, 0, 1, 'man_serious_young.png')
        generate_face(1, 0, 0, 'man_serious_old.png')
        generate_face(0, 1, 1, 'woman_smiling_young.png')
        generate_face(0, 1, 0, 'woman_smiling_old.png')
        generate_face(0, 0, 1, 'woman_serious_young.png')
        generate_face(0, 0, 0, 'woman_serious_old.png')

if __name__ == '__main__':
    main()