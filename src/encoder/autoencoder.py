"""
CNN Autoencoder baseline for semantic hashing.

A lightweight convolutional encoder that maps (B, C, H, W) image patches
to (B, hash_dim) vectors. Paired with a decoder for reconstruction-based
training, but only the encoder is needed at inference.
"""

import torch
import torch.nn as nn


class _Encoder(nn.Module):
    """Convolutional encoder: progressively downsamples spatial dims."""

    def __init__(self, in_channels: int, hash_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            # (B, C, 64, 64) → (B, 64, 32, 32)
            nn.Conv2d(in_channels, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # (B, 64, 32, 32) → (B, 128, 16, 16)
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # (B, 128, 16, 16) → (B, 256, 8, 8)
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # (B, 256, 8, 8) → (B, 512, 4, 4)
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, hash_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class _Decoder(nn.Module):
    """Transposed-conv decoder for reconstruction training."""

    def __init__(self, out_channels: int, hash_dim: int):
        super().__init__()
        self.fc = nn.Linear(hash_dim, 512 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, out_channels, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.fc(h).view(-1, 512, 4, 4)
        return self.net(x)


class CNNHashEncoder(nn.Module):
    """
    CNN autoencoder for semantic hashing.

    Training: encoder + decoder (reconstruction loss + hash regularization).
    Inference: encoder only → 128-dim hash.
    """

    def __init__(self, in_channels: int = 12, hash_dim: int = 128, patch_size: int = 64):
        super().__init__()
        self.encoder = _Encoder(in_channels, hash_dim)
        self.decoder = _Decoder(in_channels, hash_dim)
        self.hash_dim = hash_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns hash vector (B, hash_dim)."""
        return self.encoder(x)

    def forward_full(self, x: torch.Tensor):
        """Full autoencoder pass: returns (hash, reconstruction)."""
        h = self.encoder(x)
        x_recon = self.decoder(h)
        return h, x_recon


class CNNAutoEncoderLoss(nn.Module):
    """Combined reconstruction + hash quality loss."""

    def __init__(self, recon_weight: float = 1.0, hash_weight: float = 0.1):
        super().__init__()
        self.recon_weight = recon_weight
        self.hash_weight = hash_weight
        self.mse = nn.MSELoss()

    def forward(self, x: torch.Tensor, x_recon: torch.Tensor, h: torch.Tensor):
        recon_loss = self.mse(x_recon, x)

        # Encourage hash components to be decorrelated (spread information)
        h_norm = h - h.mean(dim=0)
        cov = (h_norm.T @ h_norm) / (h.size(0) - 1)
        # Penalize off-diagonal covariance (redundancy)
        eye = torch.eye(h.size(1), device=h.device)
        decorr_loss = (cov * (1 - eye)).pow(2).sum() / h.size(1)

        return self.recon_weight * recon_loss + self.hash_weight * decorr_loss
