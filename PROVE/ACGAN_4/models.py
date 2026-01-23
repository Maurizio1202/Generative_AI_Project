import torch
from torch import nn
from torch.nn.utils import spectral_norm

LATENT_SIZE = 128
N_ATTRIBUTES = 3 

def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1 or classname.find("Linear") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)

class Generator(nn.Module):
    def __init__(self, latent_dim=LATENT_SIZE, n_attrs=N_ATTRIBUTES):
        super(Generator, self).__init__()
        
        self.fc1 = nn.Sequential(
            nn.Linear(latent_dim + n_attrs, 2048),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2)
        )
        
        self.fc2 = nn.Sequential(
            nn.Linear(2048, 256 * 8 * 8),
            nn.BatchNorm1d(256 * 8 * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2)
        )
        
        # Sostituzione ConvTranspose con Upsample + Conv per evitare checkerboard artifacts
        def up_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1),
                nn.BatchNorm2d(out_ch, momentum=0.2),
                nn.LeakyReLU(0.2, inplace=True)
            )

        self.upsample_blocks = nn.Sequential(
            up_block(256, 256), # 8x8 -> 16x16
            up_block(256, 128), # 16x16 -> 32x32
            up_block(128, 64),  # 32x32 -> 64x64
        )
        
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 3, 5, stride=1, padding=2),
            nn.Tanh()
        )

    def forward(self, noise, labels):
        gen_input = torch.cat((noise, labels), -1)
        x = self.fc1(gen_input)
        x = self.fc2(x)
        x = x.view(x.shape[0], 256, 8, 8)
        x = self.upsample_blocks(x)
        return self.final_conv(x)

class Discriminator(nn.Module):
    def __init__(self, n_attrs=N_ATTRIBUTES):
        super(Discriminator, self).__init__()
        
        # Utilizzo di Spectral Normalization su ogni Conv2d
        def sn_conv(i, o):
            return nn.Sequential(
                spectral_norm(nn.Conv2d(i, o, 5, stride=2, padding=2)),
                nn.LeakyReLU(0.2, inplace=True)
            )

        self.features = nn.Sequential(
            sn_conv(3, 32),   
            sn_conv(32, 64),  
            sn_conv(64, 128), 
            sn_conv(128, 256) 
        )
        
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.4)
        
        # WGAN: Nessun Sigmoid finale per la validita' (output lineare/critic score)
        self.adv_layer = nn.Linear(256, 1)
        
        # ACGAN: Sigmoid necessario per la classificazione degli attributi
        self.aux_layer = nn.Sequential(
            nn.Linear(256, n_attrs),
            nn.Sigmoid()
        )

    def forward(self, img):
        x = self.features(img)
        x = self.gap(x)
        x = x.view(x.shape[0], -1)
        x = self.dropout(x)
        
        validity = self.adv_layer(x)
        label_pred = self.aux_layer(x)
        return validity, label_pred