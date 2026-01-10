import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import config

# --- BLOCCHI BASE PER U-NET ---
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels: mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, mid_channels),
            nn.SiLU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
            nn.SiLU(),
        )
    def forward(self, x): return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )
    def forward(self, x, emb):
        x = self.maxpool_conv(x)
        emb = self.emb_layer(emb)[:, :, None, None]
        return x + emb

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        # La conv prende in input la somma dei canali (skip + upsampled)
        # in_channels qui deve essere la somma delle dimensioni (es. 256 + 128)
        self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )
    def forward(self, x1, x2, emb):
        x1 = self.up(x1)
        # Gestione padding per dimensioni dispari (sicurezza)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        # Concatenazione Skip Connection
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        emb = self.emb_layer(emb)[:, :, None, None]
        return x + emb

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# --- MODELLO 1: CONDITIONAL U-NET (STAGE 2) ---
class ConditionalUNet(nn.Module):
    def __init__(self, c_in=config.LATENT_CHANNELS, c_out=config.LATENT_CHANNELS, time_dim=256, num_classes=config.NUM_CLASSES):
        super().__init__()
        # Embedding Tempo (Sinusoidal) + Label
        self.time_emb = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.label_emb = nn.Sequential(
            nn.Linear(num_classes, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )
        
        # Encoder
        self.inc = DoubleConv(c_in, 64)
        self.down1 = Down(64, 128, emb_dim=time_dim)
        self.down2 = Down(128, 256, emb_dim=time_dim)
        
        # Bottleneck
        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 256)
        
        # Decoder (Attenzione ai canali di input per la concat)
        # Up1: input=256(bottleneck), skip=128(down1) -> tot 384
        self.up1 = Up(256 + 128, 128, emb_dim=time_dim) 
        # Up2: input=128(up1), skip=64(inc) -> tot 192
        self.up2 = Up(128 + 64, 64, emb_dim=time_dim)
        
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)

    def forward(self, x, t, labels):
        # Embeddings
        t_emb = self.time_emb(t)
        l_emb = self.label_emb(labels)
        emb = t_emb + l_emb # Additive conditioning
        
        # Unet Path
        x1 = self.inc(x)
        x2 = self.down1(x1, emb)
        x3 = self.down2(x2, emb)
        
        x_mid = self.bot1(x3)
        x_mid = self.bot2(x_mid)
        
        x = self.up1(x_mid, x2, emb)
        x = self.up2(x, x1, emb)
        return self.outc(x)

# --- MODELLO 2: VARIATIONAL AUTOENCODER (STAGE 1) ---
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.LeakyReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.LeakyReLU()
        ) # Output: 256 x 8 x 8 (se input 64) -> No, aspetta.
        # Check dim: 64->32->16->8. L'ultimo mantiene 8x8.
        # Modifichiamo per avere 16x16 latente come discusso (f=4)
        
        # Encoder f=4
        self.enc_f4 = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.ReLU(), # 32
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(), # 16
            nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU() # 16
        )
        
        # Proiezione a Latent Space (Mean e LogVar)
        self.fc_mu = nn.Conv2d(256, config.LATENT_CHANNELS, 3, 1, 1)
        self.fc_logvar = nn.Conv2d(256, config.LATENT_CHANNELS, 3, 1, 1)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(config.LATENT_CHANNELS, 256, 3, 1, 1), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(), # 16 -> 32
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), # 32 -> 64
            nn.Conv2d(64, 3, 3, 1, 1),
            nn.Tanh()
        )

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def encode(self, x):
        h = self.enc_f4(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar