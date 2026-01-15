import torch
from torch import nn
import math

COND_SHAPE = (3,)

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

class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.ln = nn.LayerNorm([channels])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        size = x.shape[-1]
        x = x.view(-1, self.channels, size * size).swapaxes(1, 2)
        x_ln = self.ln(x)
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)
        attention_value = attention_value + x
        attention_value = self.ff_self(attention_value) + attention_value
        return attention_value.swapaxes(2, 1).view(-1, self.channels, size, size)

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim, cond_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        
        # MODIFICA: AdaGN Projection (Tempo + Condizione -> Scale & Shift)
        self.emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim + cond_dim, out_channels * 2)
        )
        
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.act = nn.GELU() # MODIFICA: SiLU -> GELU

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, t, c):
        # AdaGN Logic
        emb = self.emb_proj(torch.cat([t, c], dim=1))
        emb = emb[:, :, None, None]
        scale, shift = emb.chunk(2, dim=1)

        h = self.norm1(x)
        h = self.act(h)
        h = self.conv1(h)
        
        h = self.norm2(h)
        h = h * (1 + scale) + shift # Modulazione feature
        
        h = self.act(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.shortcut(x)

class Network(nn.Module):
    def __init__(self, time_dim=256, base_channels=128): # Puoi provare 192 se hai VRAM
        super().__init__()
        self.time_dim = time_dim
        self.time_embed = SinusoidalPositionEmbeddings(time_dim)
        
        # Canali per livello: 64x64 -> 32x32 -> 16x16 -> 8x8
        # Moltiplicatori: 1, 2, 2, 4 (es. 128 -> 256 -> 256 -> 512)
        ch = base_channels
        ch_mults = (1, 2, 2, 4) 
        
        self.pre = nn.Conv2d(3, ch, 3, padding=1)
        
        # --- DOWN (Encoder) ---
        # Livello 1 (64x64)
        self.down_b1 = nn.ModuleList([
            ResBlock(ch * ch_mults[0], ch * ch_mults[0], time_dim, COND_SHAPE[0]),
            ResBlock(ch * ch_mults[0], ch * ch_mults[0], time_dim, COND_SHAPE[0])
        ])
        self.down1 = nn.Conv2d(ch, ch * ch_mults[1], 4, stride=2, padding=1)
        
        # Livello 2 (32x32) - AGGIUNTA ATTENZIONE QUI
        self.down_b2 = nn.ModuleList([
            ResBlock(ch * ch_mults[1], ch * ch_mults[1], time_dim, COND_SHAPE[0]),
            ResBlock(ch * ch_mults[1], ch * ch_mults[1], time_dim, COND_SHAPE[0])
        ])
        self.att2 = SelfAttention(ch * ch_mults[1]) # Attenzione a 32x32 (Cruciale!)
        self.down2 = nn.Conv2d(ch * ch_mults[1], ch * ch_mults[2], 4, stride=2, padding=1)
        
        # Livello 3 (16x16)
        self.down_b3 = nn.ModuleList([
            ResBlock(ch * ch_mults[2], ch * ch_mults[2], time_dim, COND_SHAPE[0]),
            ResBlock(ch * ch_mults[2], ch * ch_mults[2], time_dim, COND_SHAPE[0])
        ])
        self.att3 = SelfAttention(ch * ch_mults[2])
        self.down3 = nn.Conv2d(ch * ch_mults[2], ch * ch_mults[3], 4, stride=2, padding=1)
        
        # Livello 4 (8x8) - Bottleneck
        self.bot1 = ResBlock(ch * ch_mults[3], ch * ch_mults[3], time_dim, COND_SHAPE[0])
        self.att_bot = SelfAttention(ch * ch_mults[3])
        self.bot2 = ResBlock(ch * ch_mults[3], ch * ch_mults[3], time_dim, COND_SHAPE[0])
        
        # --- UP (Decoder) ---
        # Risalita 1 (16x16)
        self.up3 = nn.ConvTranspose2d(ch * ch_mults[3], ch * ch_mults[2], 4, stride=2, padding=1)
        self.up_b3 = nn.ModuleList([
            # Input raddoppiato per la skip connection (concat)
            ResBlock(ch * ch_mults[2] * 2, ch * ch_mults[2], time_dim, COND_SHAPE[0]),
            ResBlock(ch * ch_mults[2], ch * ch_mults[2], time_dim, COND_SHAPE[0])
        ])
        self.att_up3 = SelfAttention(ch * ch_mults[2])
        
        # Risalita 2 (32x32)
        self.up2 = nn.ConvTranspose2d(ch * ch_mults[2], ch * ch_mults[1], 4, stride=2, padding=1)
        self.up_b2 = nn.ModuleList([
            ResBlock(ch * ch_mults[1] * 2, ch * ch_mults[1], time_dim, COND_SHAPE[0]),
            ResBlock(ch * ch_mults[1], ch * ch_mults[1], time_dim, COND_SHAPE[0])
        ])
        self.att_up2 = SelfAttention(ch * ch_mults[1]) # Attenzione a 32x32
        
        # Risalita 3 (64x64)
        self.up1 = nn.ConvTranspose2d(ch * ch_mults[1], ch * ch_mults[0], 4, stride=2, padding=1)
        self.up_b1 = nn.ModuleList([
            ResBlock(ch * ch_mults[0] * 2, ch * ch_mults[0], time_dim, COND_SHAPE[0]),
            ResBlock(ch * ch_mults[0], ch * ch_mults[0], time_dim, COND_SHAPE[0])
        ])
        
        self.post = nn.Sequential(
            nn.GroupNorm(32, ch * ch_mults[0]),
            nn.GELU(),
            nn.Conv2d(ch * ch_mults[0], 3, 3, padding=1)
        )

    def forward(self, x, t, cond):
        t_emb = self.time_embed(t)
        x = self.pre(x)
        
        # Down 1 (64x64)
        # Salviamo le skip connection dopo l'ultimo blocco del livello
        for block in self.down_b1: x = block(x, t_emb, cond)
        skip1 = x
        x = self.down1(x)
        
        # Down 2 (32x32)
        for block in self.down_b2: x = block(x, t_emb, cond)
        x = self.att2(x)
        skip2 = x
        x = self.down2(x)
        
        # Down 3 (16x16)
        for block in self.down_b3: x = block(x, t_emb, cond)
        x = self.att3(x)
        skip3 = x
        x = self.down3(x)
        
        # Bottleneck (8x8)
        x = self.bot1(x, t_emb, cond)
        x = self.att_bot(x)
        x = self.bot2(x, t_emb, cond)
        
        # Up 1 (16x16)
        x = self.up3(x)
        x = torch.cat([x, skip3], dim=1)
        for block in self.up_b3: x = block(x, t_emb, cond)
        x = self.att_up3(x)
        
        # Up 2 (32x32)
        x = self.up2(x)
        x = torch.cat([x, skip2], dim=1)
        for block in self.up_b2: x = block(x, t_emb, cond)
        x = self.att_up2(x)
        
        # Up 3 (64x64)
        x = self.up1(x)
        x = torch.cat([x, skip1], dim=1)
        for block in self.up_b1: x = block(x, t_emb, cond)
        
        return self.post(x)
