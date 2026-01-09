import torch
from torch import nn
from torch.nn.functional import mse_loss
import data
from pscan import pscan

# Dimensioni prese da data.py
PATCH_DIM = data.PATCH_DIM
ATTR_DIM = 3  # Male, Smiling, Young

# --- BLOCCHI BASE MAMBA (Invariati nella logica, adattati nei parametri) ---

class MambaBlock(nn.Module):
    def __init__(self, dim, state_size):
        super().__init__()
        self.dim = dim
        self.state_size = state_size

        # Inizializza il tensore A
        A = torch.ones(dim, state_size)
        r = torch.linspace(0.5, state_size/2, state_size)
        A *= r[None, :]
        logA = torch.log(A)
        self.logA = nn.Parameter(logA)

        self.projB = nn.Linear(dim, state_size)
        self.projC = nn.Linear(dim, state_size)
        self.projDelta = nn.Linear(dim, 1, bias=False)
        biasDelta = torch.zeros(1, 1, dim)
        self.biasDelta = nn.Parameter(biasDelta)
        self.softplus = nn.Softplus()

    def forward(self, x):
        self.clean_cached()
        A = self.computeA()
        B, C, Delta = self.computeBCDelta(x)
        Abar, Bbar = self.discretize(Delta, A, B)
        h = self.perform_scan(Abar, Bbar, x)
        y = torch.einsum('bln,bldn->bld', C, h)
        return y

    @torch.no_grad
    def inference_start(self):
        self.cached_A = self.computeA()
        self.cached_h = torch.zeros(
                1, 1, self.dim, self.state_size,
                device=self.cached_A.device)

    def clean_cached(self):
        self.cached_A = None
        self.cached_h = None

    @torch.no_grad
    def inference_step(self, x):
        A = self.cached_A
        B, C, Delta = self.computeBCDelta(x)
        Abar, Bbar = self.discretize(Delta, A, B)
        h = Abar * self.cached_h + Bbar * x[..., None]
        y = torch.einsum('bln,bldn->bld', C, h)
        self.cached_h.copy_(h)
        return y

    def computeA(self):
        return -torch.exp(self.logA)

    def computeBCDelta(self, x):
        B = self.projB(x)
        C = self.projC(x)
        Delta = self.softplus(self.biasDelta + self.projDelta(x))
        return B, C, Delta

    def discretize(self, Delta, A, B):
        DeltaA = Delta[:, :, :, None] * A[None, None, :, :]
        Abar = torch.exp(DeltaA)
        DeltaB = Delta[:, :, :, None] * B[:, :, None, :]
        Bbar = (Abar - 1.0) / (DeltaA + 1e-7) * DeltaB
        return Abar, Bbar

    def perform_scan(self, Abar, Bbar, x):
        Atilde = Abar
        Xtilde = Bbar * x[..., None]
        return pscan(Atilde, Xtilde)


class MambaLayer(nn.Module):
    def __init__(self, dim, state_size, conv_kernel=4, expansion=1):
        super().__init__()
        edim = int(dim * expansion)
        self.dim = dim
        self.edim = edim
        self.state_size = state_size
        self.conv_kernel = conv_kernel

        self.activation = nn.SiLU()
        self.proj_1 = nn.Linear(dim, edim)
        # Conv1d per processare la sequenza localmente
        self.conv = nn.Conv1d(edim, edim, conv_kernel, padding=conv_kernel-1)
        self.mamba = MambaBlock(edim, state_size)
        self.proj_2 = nn.Linear(dim, edim)
        self.proj_3 = nn.Linear(edim, dim)

    def forward(self, x):
        ex = self.proj_1(x)
        ex = self.do_conv(ex)
        ex = self.activation(ex)
        y = self.mamba(ex)
        g = self.proj_2(x)
        g = self.activation(g)
        y *= g
        y = self.proj_3(y)
        return y

    @torch.no_grad
    def inference_start(self):
        self.mamba.inference_start()
        self.cached_x = torch.zeros(1, self.conv_kernel, self.edim)

    @torch.no_grad
    def inference_step(self, x):
        if self.cached_x.device != x.device:
            self.cached_x = self.cached_x.to(device=x.device)

        ex = self.proj_1(x)
        ex = self.do_conv(ex, True)
        ex = self.activation(ex)
        y = self.mamba.inference_step(ex)
        g = self.proj_2(x)
        g = self.activation(g)
        y *= g
        y = self.proj_3(y)
        return y
        
    def do_conv(self, x, inference=False):
        if inference:
            self.cached_x = torch.cat([self.cached_x, x], dim=1)[:, 1:]
            x = self.cached_x
        L = x.shape[1]
        x = x.permute(0, 2, 1)
        y = self.conv(x)[:, :, :L]
        y = y.permute(0, 2, 1)
        if inference:
            y = y[:, -1:, :]
        return y

class ResidualMambaLayer(nn.Module):
    def __init__(self, dim, state_size, conv_kernel=4, expansion=1):
        super().__init__()
        self.mamba = MambaLayer(dim, state_size, conv_kernel, expansion)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return x + self.mamba(self.norm(x))

    def inference_start(self):
        self.mamba.inference_start()

    def inference_step(self, x):
        return x + self.mamba.inference_step(self.norm(x))


# --- MODELLO PRINCIPALE MODIFICATO PER IMMAGINI E CONDIZIONAMENTO ---

class MambaModel(nn.Module):
    def __init__(self, 
                 input_dim=PATCH_DIM,     # Input: 48 (pixel della patch)
                 output_dim=PATCH_DIM,    # Output: 48 (pixel patch successiva)
                 attr_dim=ATTR_DIM,       # Input: 3 (Attributi)
                 dim=512,                 # Dimensione interna
                 state_size=16,
                 expansion=2,             # Expansion factor
                 conv_kernel=4,
                 num_layers=8):           # Numero layers
        super().__init__()
        
        # Proiezione da patch a spazio latente
        self.patch_embedding = nn.Linear(input_dim, dim)
        
        # Proiezione degli attributi per il condizionamento
        self.attr_embedding = nn.Linear(attr_dim, dim)
        
        # Token di start apprendibile
        self.start_token = nn.Parameter(torch.randn(1, 1, dim))

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(ResidualMambaLayer(dim, state_size, 
                                         conv_kernel, expansion))
        
        self.norm_f = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, output_dim)

    def forward(self, patches, attributes):
        '''
        patches: (B, L, 48)
        attributes: (B, 3) - [Male, Smiling, Young]
        '''
        B, L, _ = patches.shape
        
        # Embedding delle patch
        x = self.patch_embedding(patches) # (B, L, dim)
        
        # LOGICA CONDIZIONATA: 
        # Start Token + Embedding Attributi = Primo input della sequenza
        attr_emb = self.attr_embedding(attributes).unsqueeze(1) # (B, 1, dim)
        start_emb = self.start_token.expand(B, 1, -1) + attr_emb
        
        # Concateniamo all'inizio: [Start, Patch_0, Patch_1, ... Patch_N-1]
        x = torch.cat([start_emb, x], dim=1) 
        
        # Passiamo attraverso i layer
        for layer in self.layers:
            x = layer(x)
            
        x = self.norm_f(x)
        logits = self.output(x)
        
        # Restituiamo fino al penultimo, perché l'ultimo predirebbe oltre la fine
        # L'elemento 0 predice la Patch 0, l'elemento 1 predice la Patch 1, ecc.
        return logits[:, :-1, :] 

    def inference_start(self):
        for layer in self.layers:
            layer.inference_start()

    def inference_step(self, x, attributes=None, first_step=False):
        '''
        Step singolo di generazione.
        Se first_step=True, usa gli attributi per creare lo start token.
        Altrimenti, usa la patch generata nello step precedente (x).
        '''
        if first_step:
             attr_emb = self.attr_embedding(attributes).unsqueeze(1) 
             x_emb = self.start_token + attr_emb
        else:
             x_emb = self.patch_embedding(x)

        for layer in self.layers:
            x_emb = layer.inference_step(x_emb)
            
        x_emb = self.norm_f(x_emb)
        return self.output(x_emb)

def parameter_count(model):
    return sum(p.numel() for p in model.parameters())

def loss_function(predicted_patches, target_patches):
    # Mean Squared Error per la regressione dei pixel
    return mse_loss(predicted_patches, target_patches)