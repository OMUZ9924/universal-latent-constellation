"""
Semantic Hash Encoder — unified interface for encoding satellite imagery
into compact, modality-invariant hash vectors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SemanticHashEncoder(nn.Module):
    """
    Encodes satellite image patches into fixed-length semantic hash vectors.

    Supports multiple backends:
      - "cnn": Convolutional autoencoder (baseline)
      - "graphsage": GraphSAGE over spatial patch graphs (primary)

    The output hash is L2-normalized so cosine similarity can be computed
    via simple dot product.
    """

    def __init__(
        self,
        in_channels: int = 12,
        hash_dim: int = 128,
        backbone: str = "cnn",
        patch_size: int = 64,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hash_dim = hash_dim
        self.backbone_name = backbone
        self.patch_size = patch_size

        if backbone == "cnn":
            from .autoencoder import CNNHashEncoder
            self.backbone = CNNHashEncoder(in_channels, hash_dim, patch_size)
        elif backbone == "graphsage":
            from .graphsage_encoder import GraphSAGEHashEncoder
            self.backbone = GraphSAGEHashEncoder(in_channels, hash_dim, patch_size)
        else:
            raise ValueError(f"Unknown backbone: {backbone}. Use 'cnn' or 'graphsage'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            L2-normalized hash vectors of shape (B, hash_dim)
        """
        h = self.backbone(x)
        return F.normalize(h, p=2, dim=-1)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode patches into semantic hashes (inference mode)."""
        self.eval()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        return self.forward(x)

    def hash_size_bytes(self) -> int:
        """Size of a single hash vector in bytes (float32)."""
        return self.hash_dim * 4

    def compression_ratio(self, raw_size_bytes: Optional[int] = None) -> float:
        """
        Compute compression ratio vs raw input.

        Args:
            raw_size_bytes: Size of raw input in bytes. If None, computed
                from in_channels × patch_size² × 2 (assuming 16-bit raw).
        """
        if raw_size_bytes is None:
            raw_size_bytes = self.in_channels * self.patch_size ** 2 * 2
        return 1.0 - (self.hash_size_bytes() / raw_size_bytes)
