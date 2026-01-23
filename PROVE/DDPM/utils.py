import torch
import os
import matplotlib.pyplot as plt
import copy

ATTR_INDICES = [20, 31, 39] 
IMAGE_SHAPE = (3, 64, 64)

class EMA:
    def __init__(self, model, decay=0.9999):
        self.model = copy.deepcopy(model)
        self.model.eval()
        self.decay = decay
        for param in self.model.parameters():
            param.requires_grad = False

    def update(self, model):
        with torch.no_grad():
            for ema_param, model_param in zip(self.model.parameters(), model.parameters()):
                ema_param.data.mul_(self.decay).add_(model_param.data, alpha=1 - self.decay)

class LinearNoiseSchedule:
    def __init__(self, L, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.L = L
        self.beta = torch.linspace(beta_start, beta_end, L, device=device)
        self.alpha = 1.0 - self.beta
        self.alpha_cumprod = torch.cumprod(self.alpha, dim=0)
        self.sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - self.alpha_cumprod)

class CosineNoiseSchedule:
    def __init__(self, L, s=0.008, device='cpu'):
        self.L = L
        self.device = device
        
        steps = L + 1
        x = torch.linspace(0, L, steps, device=device)
        alphas_cumprod = torch.cos(((x / L) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        self.alpha_cumprod = alphas_cumprod[1:]  # Togli t=0
        
        self.alpha_cumprod = torch.clamp(self.alpha_cumprod, min=0.001)
        
        self.sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - self.alpha_cumprod)

def training_epoch(dataloader, model, optimizer, ema, noise_schedule, device, L, epoch, file_log, scaler):
    model.train()
    average_loss = 0.0
    total_batches = len(dataloader)
    
    for i, (images, all_attrs) in enumerate(dataloader):
        images = (images.to(device, non_blocking=True) * 2 - 1)
        n = images.shape[0]
        
        cond = all_attrs[:, ATTR_INDICES].float().to(device, non_blocking=True)
        cond = cond * 2 - 1
        
        # CFG: Dropout casuale della condizione
        u = torch.rand((n, 1), device=device)
        cond = torch.where(u < 0.2, torch.zeros_like(cond), cond)

        t = torch.randint(0, L, (n,), device=device)
        eps = torch.randn_like(images).to(device)
        
        sqrt_alpha_bar = noise_schedule.sqrt_alpha_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar = noise_schedule.sqrt_one_minus_alpha_cumprod[t].view(-1, 1, 1, 1)
        zt = sqrt_alpha_bar * images + sqrt_one_minus_alpha_bar * eps

        # MODIFICA: Mixed Precision Context
        with torch.cuda.amp.autocast():
            predicted_eps = model(zt, t, cond)
            loss = torch.nn.functional.huber_loss(predicted_eps, eps, delta=0.5)

        optimizer.zero_grad(set_to_none=True)
        
        # MODIFICA: Scaled backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        ema.update(model)
        
        # Logging (Media mobile esponenziale per visualizzazione più fluida)
        current_loss = loss.item()
        average_loss = 0.9 * average_loss + 0.1 * current_loss if i > 0 else current_loss
        
        if i % 100 == 0:
            msg = f"Epoch {epoch+1} | Batch {i}/{total_batches} | Loss: {average_loss:.4f}"
            print(msg, flush=True)
            if file_log:
                print(msg, file=file_log, flush=True)
            
    end_msg = f"--- EPOCA {epoch+1} CONCLUSA | Loss Media: {average_loss:.4f} ---"
    print(end_msg, flush=True)
    if file_log:
        print(end_msg, file=file_log, flush=True)
        
    return average_loss

def ddim_step(zt, g, eta, tau_curr, tau_prev, noise_schedule):
    a_curr = noise_schedule.alpha_cumprod[tau_curr]
    a_prev = noise_schedule.alpha_cumprod[tau_prev] if tau_prev >= 0 else torch.tensor(1.0, device=zt.device)
    
    sigma = eta * torch.sqrt((1.0 - a_prev) / (1.0 - a_curr) * (1.0 - a_curr / a_prev))
    c1 = torch.sqrt(a_prev / a_curr)
    c2 = torch.sqrt(1.0 - a_prev - sigma**2) - torch.sqrt(a_prev * (1.0 - a_curr) / a_curr)
    eps = torch.randn_like(zt)
    z_prev = c1 * zt + c2 * g + sigma * eps
    return z_prev

def save_results(ema_model, noise_schedule, device, L, epoch, results_dir, writer=None):
    conditions = torch.tensor([
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [ 1, -1, -1], [ 1, -1, 1], [ 1, 1, -1], [ 1, 1, 1]
    ]).float().to(device)
    
    n = conditions.shape[0]
    z = torch.randn(n, *IMAGE_SHAPE, device=device)
    cond0 = torch.zeros_like(conditions) 
    
    tau = list(range(0, L, 20)) 
    
    # PARAMETRI DA TUNARE
    lam = 2           # Guidance Scale
    rescale_phi = 0.6   # Quanto forzare la normalizzazione (0.7 è standard)

    ema_model.eval()
    with torch.no_grad():
        for kt in reversed(range(len(tau))):
            tau_curr = tau[kt]
            tau_prev = tau[kt-1] if kt > 0 else -1
            t = torch.tensor(tau_curr).view(1).expand(n).to(device)

            with torch.cuda.amp.autocast():
                g1 = ema_model(z, t, conditions) # Condizionato
                g0 = ema_model(z, t, cond0)      # Non condizionato
            
            # --- GUIDANCE STANDARD ---
            g_cfg = g0 + lam * (g1 - g0)

            # --- TRUCCO: GUIDANCE RESCALE ---
            # Calcoliamo la deviazione standard del condizionato (g1) e del risultato (g_cfg)
            std_g1 = g1.std(dim=(1,2,3), keepdim=True)
            std_cfg = g_cfg.std(dim=(1,2,3), keepdim=True)
            
            # Riscaliamo g_cfg per avere la stessa "energia" di g1
            g_rescaled = g_cfg * (std_g1 / std_cfg)
            
            # Interpoliamo tra il risultato grezzo e quello riscalato
            g = g_rescaled * rescale_phi + g_cfg * (1 - rescale_phi)
            # --------------------------------

            z = ddim_step(z, g, 0.0, tau_curr, tau_prev, noise_schedule)

    z = (z + 1) / 2
    z = z.clamp(0, 1)
    
    z = z.cpu()
    plt.figure(figsize=(15, 6))
    labels = ["F,NoS,Old", "F,NoS,Yng", "F,Smi,Old", "F,Smi,Yng",
              "M,NoS,Old", "M,NoS,Yng", "M,Smi,Old", "M,Smi,Yng"]
    for i in range(8):
        plt.subplot(2, 4, i+1)
        plt.imshow(z[i].permute(1, 2, 0))
        plt.title(labels[i])
        plt.axis('off')
    
    save_path = os.path.join(results_dir, f"sample_epoch_{epoch+1}.png")
    plt.savefig(save_path)
    plt.close()
