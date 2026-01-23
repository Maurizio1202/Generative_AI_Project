import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import CelebA
from models import Generator, Discriminator, weights_init_normal
from utils import save_results
from config import BATCH_SIZE, LR, BETA1, BETA2, LAMBDA_GP, DATASET_ROOT, RESULTS_DIR, CHECKPOINT_DIR, DEVICE, NUM_WORKERS, LATENT_SIZE, N_ATTRIBUTES

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def compute_gradient_penalty(D, real_samples, fake_samples):
    """Calcola la Gradient Penalty per WGAN-GP"""
    alpha = torch.rand(real_samples.size(0), 1, 1, 1).to(DEVICE)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates, _ = D(interpolates)
    fake = torch.ones(d_interpolates.shape).to(DEVICE)
    
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

def main():
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = CelebA(root_dir=DATASET_ROOT, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    gen = Generator().to(DEVICE)
    disc = Discriminator().to(DEVICE)
    
    gen.apply(weights_init_normal)
    disc.apply(weights_init_normal)

    gen_opt = torch.optim.Adam(gen.parameters(), lr=LR, betas=(BETA1, BETA2))
    disc_opt = torch.optim.Adam(disc.parameters(), lr=LR, betas=(BETA1, BETA2))
    
    aux_criterion = nn.BCELoss()

    for epoch in range(200):
        for i, (real_imgs, labels) in enumerate(dataloader):
            batch_sz = real_imgs.size(0)
            real_imgs, labels = real_imgs.to(DEVICE), labels.to(DEVICE)
            
            # TRAIN DISCRIMINATOR
            disc_opt.zero_grad()

            # Immagini reali
            v_real, p_real = disc(real_imgs)
            smooth_val = torch.empty(labels.shape).uniform_(0.7, 1.0).to(DEVICE)
            smooth_labels = labels * smooth_val 
            
            # Immagini fake
            noise = torch.randn(batch_sz, LATENT_SIZE, device=DEVICE)
            gen_labels = torch.randint(0, 2, (batch_sz, N_ATTRIBUTES), device=DEVICE).float()
            fake_imgs = gen(noise, gen_labels)
            v_fake, p_fake = disc(fake_imgs.detach())
            
            # WGAN Loss + GP + ACGAN Auxiliary Loss
            gp = compute_gradient_penalty(disc, real_imgs.data, fake_imgs.data)
            
            # Adversarial Loss: massimizzare (v_real - v_fake) -> minimizzare (-v_real + v_fake)
            d_loss_adv = -torch.mean(v_real) + torch.mean(v_fake)
            d_loss_aux = (aux_criterion(p_real, smooth_labels) + aux_criterion(p_fake, gen_labels)) / 2
            d_loss = d_loss_adv + LAMBDA_GP * gp + d_loss_aux

            d_loss.backward()
            disc_opt.step()

            # TRAIN GENERATOR
            if i % 1 == 0: 
                gen_opt.zero_grad()
                
                # Generazione nuove immagini fake per il passo del generatore
                v_g, p_g = disc(fake_imgs)
                
                # Loss: minimizzare -v_g (equivalente a massimizzare il punteggio del discriminatore)
                g_loss_adv = -torch.mean(v_g)
                g_loss_aux = aux_criterion(p_g, gen_labels)
                
                g_loss = g_loss_adv + g_loss_aux
                g_loss.backward()
                gen_opt.step()

            if i % 100 == 0:
                print(f"[{epoch}][{i}/{len(dataloader)}] D_loss: {d_loss.item():.4f} G_loss: {g_loss.item():.4f} GP: {gp.item():.4f}")

        save_results(gen, DEVICE, epoch, RESULTS_DIR)
        torch.save(gen.state_dict(), os.path.join(CHECKPOINT_DIR, "gen_last.pth"))
        torch.save(disc.state_dict(), os.path.join(CHECKPOINT_DIR, "disc_last.pth"))

if __name__ == "__main__":
    main()