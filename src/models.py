"""Model definitions for Lab 4 (AE, VAE, DCGAN). Kept importable by the notebooks."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def weights_init(m, std=0.02):
    """DCGAN-style N(0, 0.02) initialization."""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            nn.init.zeros_(m.bias.data)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, std)
        nn.init.zeros_(m.bias.data)


# ---------------------------------------------------------------- Auto-encoder
class AE(nn.Module):
    """Fully-connected auto-encoder: 784 -> 256 -> 64 -> latent_dim -> 64 -> 256 -> 784."""

    def __init__(self, latent_dim=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 784), nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x.flatten(1))
        return self.decoder(z), z


# ----------------------------------------------------- Variational auto-encoder
class VAE(nn.Module):
    """FC VAE: encoder outputs mu and logvar, reparameterization trick, mirrored decoder."""

    def __init__(self, latent_dim=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 784), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.enc(x.flatten(1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar, z

    @torch.no_grad()
    def decode(self, z):
        return self.decoder(z)

    def loss(self, x, recon, mu, logvar, beta=1.0):
        # BCE summed over pixels (as in the classic VAE formulation) + KL to N(0, I)
        bce = F.binary_cross_entropy(recon, x.flatten(1), reduction="sum")
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return bce + beta * kl, bce, kl


# ------------------------------------------------------------------------- GAN
class Generator(nn.Module):
    """DCGAN generator: z(100) -> 4x4 -> 8 -> 16 -> 32 -> (64) -> 3, Tanh output in [-1,1]."""

    def __init__(self, z_dim=100, img_size=64):
        super().__init__()
        blocks = [
            nn.ConvTranspose2d(z_dim, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(True),
        ]
        if img_size == 64:
            blocks += [nn.ConvTranspose2d(32, 3, 4, 2, 1, bias=True), nn.Tanh()]
        else:  # 32x32 -> already at target resolution
            blocks += [nn.Conv2d(32, 3, 3, padding=1), nn.Tanh()]
        self.net = nn.Sequential(*blocks)

    def forward(self, z):
        return self.net(z.view(z.size(0), z.size(1), 1, 1))


class Discriminator(nn.Module):
    """DCGAN discriminator: 3x(64) -> ... -> 4x4 -> 1 logit (BCEWithLogitsLoss)."""

    def __init__(self, img_size=64):
        super().__init__()
        blocks = [
            nn.Conv2d(3, 32, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
        ]
        if img_size == 64:
            blocks += [
                nn.Conv2d(128, 256, 4, 2, 1, bias=False),
                nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True),
            ]
        blocks += [nn.Conv2d(256 if img_size == 64 else 128, 1, 4, 1, 0)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x).view(-1)
