import torch
import torch.nn as nn
import torch.nn.functional as F
from config import EMBEDDING_DIM, NUM_EMBEDDINGS, COMMITMENT_BETA

# --- VQ-VAE COMPONENTS ---

class VectorQuantizer(nn.Module):
    """
    Implementazione del layer di quantizzazione vettoriale come descritto nelle slide.
    Riferimenti: [cite: 94-111, 196-204]
    """
    def __init__(self, num_embeddings, embedding_dim, commitment_cost):
        super(VectorQuantizer, self).__init__()
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings
        self._commitment_cost = commitment_cost # Beta [cite: 261]
        
        # Codebook E [cite: 104]
        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        self._embedding.weight.data.uniform_(-1/self._num_embeddings, 1/self._num_embeddings)

    def forward(self, inputs):
        # inputs: [Batch, Channels, Height, Width] -> convertiamo in [Batch*H*W, Channels]
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape
        flat_input = inputs.view(-1, self._embedding_dim) # z_e(x) appiattito

        # Calcolo distanze ||z_e(x) - e_j||^2 [cite: 110]
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self._embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self._embedding.weight.t()))
            
        # Encoding: k = argmin_j ||z_e(x) - e_j|| [cite: 110]
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        
        # Quantize: z_q(x) = e_k [cite: 128]
        quantized = self._embedding(encoding_indices).view(input_shape)
        
        # Losses [cite: 267]
        # VQ Loss: ||SG(z_e(x)) - e_k||^2
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        # Commitment Loss: ||z_e(x) - SG(e_k)||^2
        commitment_loss = F.mse_loss(quantized.detach(), inputs)
        
        loss = q_latent_loss + self._commitment_cost * commitment_loss

        # Straight Through Estimator: z_q = z_e + SG(z_q - z_e) [cite: 203]
        quantized = inputs + (quantized - inputs).detach()
        
        # Ritorna al formato [B, C, H, W]
        return quantized.permute(0, 3, 1, 2).contiguous(), loss, encoding_indices

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_hiddens):
        super(ResidualBlock, self).__init__()
        self._block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(in_channels=in_channels, out_channels=num_residual_hiddens, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(in_channels=num_residual_hiddens, out_channels=num_hiddens, kernel_size=1, stride=1, bias=False)
        )
    
    def forward(self, x):
        return x + self._block(x)

class Encoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens):
        super(Encoder, self).__init__()
        # Downsampling per ottenere latent 16x16 da 64x64 (diviso 4)
        self._conv_1 = nn.Conv2d(in_channels=in_channels, out_channels=num_hiddens//2, kernel_size=4, stride=2, padding=1)
        self._conv_2 = nn.Conv2d(in_channels=num_hiddens//2, out_channels=num_hiddens, kernel_size=4, stride=2, padding=1)
        self._conv_3 = nn.Conv2d(in_channels=num_hiddens, out_channels=num_hiddens, kernel_size=3, stride=1, padding=1)
        self._residual_stack = nn.ModuleList([
            ResidualBlock(num_hiddens, num_hiddens, num_residual_hiddens) 
            for _ in range(num_residual_layers)
        ])

    def forward(self, inputs):
        x = F.relu(self._conv_1(inputs))
        x = F.relu(self._conv_2(x))
        x = self._conv_3(x)
        for block in self._residual_stack:
            x = block(x)
        return x

class Decoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens):
        super(Decoder, self).__init__()
        self._conv_1 = nn.Conv2d(in_channels=in_channels, out_channels=num_hiddens, kernel_size=3, stride=1, padding=1)
        self._residual_stack = nn.ModuleList([
            ResidualBlock(num_hiddens, num_hiddens, num_residual_hiddens) 
            for _ in range(num_residual_layers)
        ])
        # Upsampling per tornare a 64x64
        self._conv_trans_1 = nn.ConvTranspose2d(in_channels=num_hiddens, out_channels=num_hiddens//2, kernel_size=4, stride=2, padding=1)
        self._conv_trans_2 = nn.ConvTranspose2d(in_channels=num_hiddens//2, out_channels=3, kernel_size=4, stride=2, padding=1)

    def forward(self, inputs):
        x = self._conv_1(inputs)
        for block in self._residual_stack:
            x = block(x)
        x = F.relu(self._conv_trans_1(x))
        x = self._conv_trans_2(x)
        return x

class VQVAE(nn.Module):
    def __init__(self, num_hiddens=128, num_residual_layers=2, num_residual_hiddens=32, 
                 num_embeddings=NUM_EMBEDDINGS, embedding_dim=EMBEDDING_DIM, commitment_cost=COMMITMENT_BETA):
        super(VQVAE, self).__init__()
        self._encoder = Encoder(3, num_hiddens, num_residual_layers, num_residual_hiddens)
        self._pre_vq_conv = nn.Conv2d(in_channels=num_hiddens, out_channels=embedding_dim, kernel_size=1, stride=1)
        self._vq_vae = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self._decoder = Decoder(embedding_dim, num_hiddens, num_residual_layers, num_residual_hiddens)

    def forward(self, x):
        z_e = self._encoder(x)
        z_e = self._pre_vq_conv(z_e)
        
        # Correzione: La VectorQuantizer restituisce 3 valori: (quantized, loss, indices)
        quantized, loss, _ = self._vq_vae(z_e)
        
        x_recon = self._decoder(quantized)
        return x_recon, loss, quantized

# --- CONDITIONAL GENERATION PRIOR (PixelCNN) ---

class MaskedConv2d(nn.Conv2d):
    def __init__(self, mask_type, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer('mask', self.weight.data.clone())
        _, _, kH, kW = self.weight.size()
        self.mask.fill_(1)
        self.mask[:, :, kH // 2, kW // 2 + (mask_type == 'B'):] = 0
        self.mask[:, :, kH // 2 + 1:] = 0

    def forward(self, x):
        self.weight.data *= self.mask
        return super().forward(x)

class ConditionalPixelCNN(nn.Module):
    """
    Impara p(z | attributes).
    Input: tensore di indici discreti (codebook indices).
    Conditioning: vettore attributi.
    """
    def __init__(self, num_embeddings=NUM_EMBEDDINGS, num_cond=3, num_layers=8, kernel_size=5, hidden_dim=64):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding = nn.Embedding(num_embeddings, hidden_dim)
        
        # Project conditioning to match hidden dimensions
        self.cond_proj = nn.Linear(num_cond, hidden_dim)
        
        layers = []
        layers.append(MaskedConv2d('A', hidden_dim, hidden_dim, kernel_size, 1, kernel_size//2, bias=False))
        layers.append(nn.BatchNorm2d(hidden_dim))
        layers.append(nn.ReLU(True))
        
        for _ in range(num_layers):
            layers.append(MaskedConv2d('B', hidden_dim, hidden_dim, kernel_size, 1, kernel_size//2, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU(True))
            
        self.layers = nn.Sequential(*layers)
        self.out = nn.Conv2d(hidden_dim, num_embeddings, 1)

    def forward(self, x, cond):
        # x: [Batch, H, W] (indices)
        # cond: [Batch, Num_Attrs]
        
        x = self.embedding(x).permute(0, 3, 1, 2) # [B, Hidden, H, W]
        
        # Aggiunge condizionamento spaziale
        c = self.cond_proj(cond).unsqueeze(-1).unsqueeze(-1) # [B, Hidden, 1, 1]
        x = x + c 
        
        x = self.layers(x)
        return self.out(x)