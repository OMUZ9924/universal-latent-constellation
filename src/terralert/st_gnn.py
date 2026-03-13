"""
Spatio-Temporal Graph Neural Network for FR-Alert Coverage Prediction.

Models how 4G/5G Cell Broadcast signals propagate through terrain and
urban morphology, directly addressing two key failure modes:

  - Spatial Masking (Trous dans la raquette):
      Terrain hills and concrete buildings block signal inside the alert zone.
  - Spillover (Effets de bord):
      Signal leaks far beyond administrative boundaries due to open corridors.

Architecture:
  - Spatial encoder  : 3-layer Graph Attention Network (GATConv) — attention
                       heads learn terrain-aware, anisotropic message passing.
  - Temporal module  : Gated Recurrent Unit (GRU) — models time evolution of
                       alert zones (e.g., antenna activation sequence).
  - Prediction head  : MLP → sigmoid → per-node coverage probability.

Node features (5):  elevation_norm, building_density, eirp_influence,
                    x_norm, y_norm.
Edge topology:      spatial proximity (radius edges from TerrainGraphBuilder).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from typing import Optional


class SpatialRFEncoder(nn.Module):
    """
    Graph Attention encoder that learns spatial RF propagation patterns.

    GAT attention weights implicitly learn the anisotropic nature of
    signal propagation: edges crossing mountain ridges or dense urban
    blocks should carry less information than open-field edges.

    Args:
        in_channels:  Number of input node features (default 5).
        hidden_dim:   Hidden representation dimension (must be divisible
                      by ``n_heads``).
        out_dim:      Output embedding dimension per node.
        n_heads:      Number of attention heads.
        n_layers:     Number of GATConv message-passing layers.
        dropout:      Dropout probability on attention weights.
    """

    def __init__(
        self,
        in_channels: int = 5,
        hidden_dim: int = 64,
        out_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"
        head_dim = hidden_dim // n_heads

        self.in_proj = nn.Linear(in_channels, hidden_dim)

        self.gat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.gat_layers.append(
                GATConv(hidden_dim, head_dim, heads=n_heads, concat=True, dropout=dropout)
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x:          (N, in_channels) node feature matrix.
            edge_index: (2, E) directed edge list.

        Returns:
            (N, out_dim) per-node spatial RF embeddings.
        """
        h = self.in_proj(x)
        for gat, norm in zip(self.gat_layers, self.norms):
            h_new = gat(h, edge_index)
            h = F.relu(norm(h + h_new), inplace=True)
        return self.out_proj(h)


class TERRALERTModel(nn.Module):
    """
    Spatio-Temporal GNN for FR-Alert Cell Broadcast coverage prediction.

    Given a sequence of T graph snapshots (same topology, features change
    as antennas activate over time), predicts the per-node coverage
    probability at each timestep.

    Typical usage:
        - T=1:  single static prediction (e.g., all antennas on)
        - T>1:  temporal simulation (progressive alert zone expansion)

    Args:
        in_channels:  Number of node features (default 5).
        hidden_dim:   Internal embedding dimension.
        n_heads:      GAT attention heads.
        n_gat_layers: Number of spatial message-passing layers.
        dropout:      Dropout on attention and GRU.
    """

    def __init__(
        self,
        in_channels: int = 5,
        hidden_dim: int = 64,
        n_heads: int = 4,
        n_gat_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.spatial_encoder = SpatialRFEncoder(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_gat_layers,
            dropout=dropout,
        )

        # GRU processes each node's temporal embedding sequence
        self.temporal_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )

        # Per-node coverage probability head
        self.coverage_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass for a temporal sequence of graph snapshots.

        Args:
            x_seq:      (T, N, F) node features over T timesteps.
            edge_index: (2, E) shared graph topology (fixed across time).

        Returns:
            (N, 1) per-node coverage probability at the final timestep.
        """
        T, N, _ = x_seq.shape

        # Encode each timestep spatially → list of (N, hidden_dim) tensors
        spatial_embeds = [
            self.spatial_encoder(x_seq[t], edge_index) for t in range(T)
        ]
        # (N, T, hidden_dim) — each node has a temporal sequence
        h_seq = torch.stack(spatial_embeds, dim=1)

        # GRU over each node's time series; output (N, T, hidden_dim)
        gru_out, _ = self.temporal_gru(h_seq)
        h_final = gru_out[:, -1, :]  # Final timestep: (N, hidden_dim)

        return self.coverage_head(h_final)  # (N, 1)

    def predict_single(self, data: Data) -> torch.Tensor:
        """
        Predict coverage for a single static graph snapshot (T=1).

        Convenience wrapper that avoids the caller needing to manage
        the time dimension.

        Args:
            data: PyG ``Data`` with ``x`` (N, F) and ``edge_index`` (2, E).

        Returns:
            (N, 1) per-node coverage probability.
        """
        x_seq = data.x.unsqueeze(0)  # (1, N, F)
        return self.forward(x_seq, data.edge_index)

    def predict_sequence(
        self,
        data_sequence: list,
    ) -> torch.Tensor:
        """
        Predict coverage from a list of graph snapshots sharing topology.

        Args:
            data_sequence: List of T PyG ``Data`` objects (same edge_index).

        Returns:
            (N, 1) per-node coverage probability at the final timestep.
        """
        T = len(data_sequence)
        x_seq = torch.stack(
            [d.x for d in data_sequence], dim=0
        )  # (T, N, F)
        edge_index = data_sequence[-1].edge_index
        return self.forward(x_seq, edge_index)
