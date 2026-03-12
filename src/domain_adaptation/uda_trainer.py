"""
Unsupervised Domain Adaptation Trainer.

Aligns the hash distributions of two different modalities (e.g., optical and SAR)
using adversarial training. A discriminator tries to distinguish which modality
produced a given hash; the encoders are trained to fool it.

This ensures that the same location produces similar hashes regardless of
which sensor captured it — the core "modality invariance" property.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DomainDiscriminator(nn.Module):
    """Binary classifier: predicts whether a hash came from optical or SAR."""

    def __init__(self, hash_dim: int = 128, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hash_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class UDATrainer:
    """
    Trains two encoders (optical + SAR) with adversarial domain adaptation.

    The goal: make the discriminator unable to tell optical hashes from SAR hashes.
    When this succeeds, the hash space is modality-invariant.
    """

    def __init__(
        self,
        optical_encoder: nn.Module,
        sar_encoder: nn.Module,
        hash_dim: int = 128,
        lr_encoder: float = 1e-4,
        lr_disc: float = 1e-4,
        lambda_adv: float = 1.0,
        lambda_align: float = 0.5,
    ):
        self.optical_encoder = optical_encoder
        self.sar_encoder = sar_encoder
        self.discriminator = DomainDiscriminator(hash_dim)
        self.lambda_adv = lambda_adv
        self.lambda_align = lambda_align

        # Optimizers
        encoder_params = list(optical_encoder.parameters()) + list(
            sar_encoder.parameters()
        )
        self.opt_encoder = torch.optim.Adam(encoder_params, lr=lr_encoder)
        self.opt_disc = torch.optim.Adam(
            self.discriminator.parameters(), lr=lr_disc
        )

    def train_step(
        self,
        optical_batch: torch.Tensor,
        sar_batch: torch.Tensor,
        paired: bool = True,
    ) -> dict:
        """
        One training step.

        Args:
            optical_batch: (B, C_opt, H, W) optical patches
            sar_batch: (B, C_sar, H, W) SAR patches
            paired: If True, optical[i] and sar[i] are co-registered
                (same location), enabling direct alignment loss.

        Returns:
            Dictionary of loss values for logging.
        """
        device = optical_batch.device

        # Encode both modalities
        h_opt = self.optical_encoder(optical_batch)
        h_sar = self.sar_encoder(sar_batch)

        # ── Step 1: Train discriminator ──
        self.opt_disc.zero_grad()

        pred_opt = self.discriminator(h_opt.detach())
        pred_sar = self.discriminator(h_sar.detach())

        labels_opt = torch.ones(h_opt.size(0), 1, device=device)
        labels_sar = torch.zeros(h_sar.size(0), 1, device=device)

        loss_disc = F.binary_cross_entropy_with_logits(pred_opt, labels_opt) + \
                    F.binary_cross_entropy_with_logits(pred_sar, labels_sar)
        loss_disc.backward()
        self.opt_disc.step()

        # ── Step 2: Train encoders (fool discriminator) ──
        self.opt_encoder.zero_grad()

        h_opt = self.optical_encoder(optical_batch)
        h_sar = self.sar_encoder(sar_batch)

        # Adversarial loss: encoders want discriminator to output 0.5
        pred_opt = self.discriminator(h_opt)
        pred_sar = self.discriminator(h_sar)
        loss_adv = F.binary_cross_entropy_with_logits(pred_opt, labels_sar) + \
                   F.binary_cross_entropy_with_logits(pred_sar, labels_opt)

        # Direct alignment loss (if paired)
        loss_align = torch.tensor(0.0, device=device)
        if paired:
            # Normalize and compute cosine distance
            h_opt_n = F.normalize(h_opt, dim=-1)
            h_sar_n = F.normalize(h_sar, dim=-1)
            cosine_sim = (h_opt_n * h_sar_n).sum(dim=-1)
            loss_align = (1 - cosine_sim).mean()

        loss_enc = self.lambda_adv * loss_adv + self.lambda_align * loss_align
        loss_enc.backward()
        self.opt_encoder.step()

        return {
            "loss_disc": loss_disc.item(),
            "loss_adv": loss_adv.item(),
            "loss_align": loss_align.item(),
            "loss_total": loss_enc.item(),
        }

    def to(self, device: torch.device) -> "UDATrainer":
        self.optical_encoder = self.optical_encoder.to(device)
        self.sar_encoder = self.sar_encoder.to(device)
        self.discriminator = self.discriminator.to(device)
        return self
