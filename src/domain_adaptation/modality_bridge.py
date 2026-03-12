"""
Modality Bridge — high-level API for cross-modal hash alignment.

Wraps the UDA training loop and provides simple encode methods
that produce modality-invariant hashes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from .uda_trainer import UDATrainer


class ModalityBridge(nn.Module):
    """
    Aligns optical and SAR encoders so they produce matching hashes
    for co-registered observations of the same location.

    Usage:
        bridge = ModalityBridge(hash_dim=128)
        bridge.align(optical_patches, sar_patches, epochs=50)

        h_opt = bridge.encode_optical(patch)
        h_sar = bridge.encode_sar(patch)
        # cosine_similarity(h_opt, h_sar) > 0.92
    """

    def __init__(
        self,
        hash_dim: int = 128,
        optical_channels: int = 12,
        sar_channels: int = 2,
        patch_size: int = 64,
        backbone: str = "cnn",
    ):
        super().__init__()
        self.hash_dim = hash_dim

        from ..encoder.semantic_hash import SemanticHashEncoder

        self.optical_encoder = SemanticHashEncoder(
            in_channels=optical_channels,
            hash_dim=hash_dim,
            backbone=backbone,
            patch_size=patch_size,
        )
        self.sar_encoder = SemanticHashEncoder(
            in_channels=sar_channels,
            hash_dim=hash_dim,
            backbone=backbone,
            patch_size=patch_size,
        )

    def align(
        self,
        optical_patches: torch.Tensor,
        sar_patches: torch.Tensor,
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 1e-4,
        paired: bool = True,
        verbose: bool = True,
    ) -> dict:
        """
        Train cross-modal alignment.

        Args:
            optical_patches: (N, C_opt, H, W) optical dataset
            sar_patches: (N, C_sar, H, W) SAR dataset (co-registered if paired=True)
            epochs: Number of training epochs
            batch_size: Batch size
            lr: Learning rate
            paired: Whether optical[i] and sar[i] are co-registered
            verbose: Print progress

        Returns:
            Training history dict
        """
        device = next(self.parameters()).device if len(list(self.parameters())) > 0 else torch.device("cpu")

        trainer = UDATrainer(
            optical_encoder=self.optical_encoder,
            sar_encoder=self.sar_encoder,
            hash_dim=self.hash_dim,
            lr_encoder=lr,
            lr_disc=lr,
        )
        trainer.to(device)

        n = optical_patches.size(0)
        history = {"loss_disc": [], "loss_align": [], "loss_total": []}

        for epoch in range(epochs):
            perm = torch.randperm(n)
            epoch_losses = {"loss_disc": 0, "loss_align": 0, "loss_total": 0}
            n_batches = 0

            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                opt_batch = optical_patches[idx].to(device)
                sar_batch = sar_patches[idx].to(device)

                losses = trainer.train_step(opt_batch, sar_batch, paired=paired)
                for k in epoch_losses:
                    epoch_losses[k] += losses[k]
                n_batches += 1

            for k in epoch_losses:
                epoch_losses[k] /= max(n_batches, 1)
                history[k].append(epoch_losses[k])

            if verbose and (epoch + 1) % 10 == 0:
                print(
                    f"  Epoch {epoch+1}/{epochs} — "
                    f"disc: {epoch_losses['loss_disc']:.4f}, "
                    f"align: {epoch_losses['loss_align']:.4f}, "
                    f"total: {epoch_losses['loss_total']:.4f}"
                )

        return history

    @torch.no_grad()
    def encode_optical(self, x: torch.Tensor) -> torch.Tensor:
        self.optical_encoder.eval()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        return self.optical_encoder(x)

    @torch.no_grad()
    def encode_sar(self, x: torch.Tensor) -> torch.Tensor:
        self.sar_encoder.eval()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        return self.sar_encoder(x)

    def cross_modal_similarity(
        self, optical_patch: torch.Tensor, sar_patch: torch.Tensor
    ) -> float:
        """Compute cosine similarity between optical and SAR hashes."""
        h_opt = self.encode_optical(optical_patch)
        h_sar = self.encode_sar(sar_patch)
        return F.cosine_similarity(h_opt, h_sar, dim=-1).mean().item()
