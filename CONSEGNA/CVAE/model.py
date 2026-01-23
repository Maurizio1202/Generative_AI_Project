import torch
import torch.nn as nn
import torch.nn.functional as F
from config import HIDDEN_SIZE, LATENT_SIZE, NUM_CLASSES

class CVAE(nn.Module):
    def __init__(self, image_channels=3, hidden_size=HIDDEN_SIZE, latent_size=LATENT_SIZE, num_classes=NUM_CLASSES):
        super(CVAE, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(image_channels, 32, 4, 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
        )
        
        self.encoder_mean = nn.Linear(hidden_size, latent_size)
        self.encoder_logvar = nn.Linear(hidden_size, latent_size)
        
        self.fc1 = nn.Linear(hidden_size, hidden_size - num_classes)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(latent_size, latent_size - num_classes)
        self.fc4 = nn.Linear(latent_size, hidden_size)

        self.decoder = nn.Sequential(
            nn.Unflatten(1, (hidden_size, 1, 1)), 
            nn.ConvTranspose2d(hidden_size, 128, 5, 2),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 5, 2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 6, 2),
            nn.ReLU(),
            nn.ConvTranspose2d(32, image_channels, 6, 2),
            nn.Sigmoid()
        )

    def sample(self, log_var, mean):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mean)

    def forward(self, x, a):
        x = self.encoder(x)
        x = self.fc1(x)
        x = torch.cat((x, a), 1) 
        x = self.fc2(x)

        mu = self.encoder_mean(x)
        logvar = self.encoder_logvar(x)
        z = self.sample(logvar, mu)

        z = self.fc3(z)
        z = torch.cat((z, a), 1) 
        x = self.fc4(z)
        x = self.decoder(x)

        return x, mu, logvar