import torch
import torch.nn as nn
from vq_layer import VectorQuantizer

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, hidden_dim, kernel_size=3, padding=1):
        super(ResidualBlock, self).__init__()
        # Adattatore se canali input != hidden
        self.process_input = nn.Identity()
        if in_channels != hidden_dim:
             self.process_input = nn.Conv2d(in_channels, hidden_dim, 1)

        self.conv1 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=padding)
        self.relu = nn.ReLU(True)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, 1)

    def forward(self, x):
        x_processed = self.process_input(x)
        return x_processed + self.conv2(self.relu(self.conv1(x_processed)))

class VQVAE(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost, num_labels=3):
        super(VQVAE, self).__init__()
        
        # --- ENCODER ---
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(64, embedding_dim, 3, 1, 1),
            ResidualBlock(embedding_dim, embedding_dim),
            ResidualBlock(embedding_dim, embedding_dim)
        )
        
        # --- QUANTIZER ---
        self.vq_layer = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        
        # --- DECODER (Condizionale) ---
        decoder_input_dim = embedding_dim + num_labels
        
        self.decoder = nn.Sequential(
            ResidualBlock(decoder_input_dim, embedding_dim),
            ResidualBlock(embedding_dim, embedding_dim),
            
            nn.ConvTranspose2d(embedding_dim, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(32, 3, 3, 1, 1),
            nn.Sigmoid() 
        )

    def forward(self, x, labels):
        # 1. Encode
        z = self.encoder(x)
        
        # 2. Quantize
        quantized, vq_loss = self.vq_layer(z)
        
        # --- CONDIZIONAMENTO ---
        # Espansione spaziale delle labels per concatenarle alla feature map
        labels_expanded = labels.view(labels.size(0), labels.size(1), 1, 1)
        labels_expanded = labels_expanded.expand(-1, -1, quantized.size(2), quantized.size(3))
        
        decoder_input = torch.cat([quantized, labels_expanded], dim=1)
        
        # 3. Decode
        reconstruction = self.decoder(decoder_input)
        
        return reconstruction, vq_loss