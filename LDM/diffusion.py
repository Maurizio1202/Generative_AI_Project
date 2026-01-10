import torch
import torch.nn as nn
import config

class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, device=config.DEVICE):
        self.noise_steps = noise_steps
        self.beta = torch.linspace(beta_start, beta_end, noise_steps).to(device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)
        self.device = device

    def noise_images(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        epsilon = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * epsilon, epsilon

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,), device=self.device)

    def sample(self, model, n, labels, cfg_scale=config.GUIDANCE_SCALE):
        """
        Generazione con Classifier-Free Guidance.
        labels: tensore (n, 3) con gli attributi desiderati.
        """
        model.eval()
        with torch.no_grad():
            x = torch.randn((n, config.LATENT_CHANNELS, config.LATENT_SIZE, config.LATENT_SIZE)).to(self.device)
            
            for i in reversed(range(1, self.noise_steps)):
                t = (torch.ones(n) * i).long().to(self.device).unsqueeze(1).float() / self.noise_steps
                
                # --- CLASSIFIER-FREE GUIDANCE STEP  ---
                # 1. Predizione condizionata (con le label vere)
                predicted_noise_cond = model(x, t, labels)
                
                # 2. Predizione incondizionata (con label "nulla", es. zeri)
                null_labels = torch.zeros_like(labels).to(self.device)
                predicted_noise_uncond = model(x, t, null_labels)
                
                # 3. Combinazione lineare
                predicted_noise = torch.lerp(predicted_noise_uncond, predicted_noise_cond, cfg_scale)
                # Equivalente a: uncond + scale * (cond - uncond)

                alpha = self.alpha[i][None, None, None, None]
                alpha_hat = self.alpha_hat[i][None, None, None, None]
                beta = self.beta[i][None, None, None, None]
                
                if i > 1:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)
                    
                x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
                
        model.train()
        return x # Ritorna il latent vector denoised