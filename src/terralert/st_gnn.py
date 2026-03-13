"""
Spatio-Temporal GNN for TERRALERT coverage prediction.

Architecture:
  - Spatial encoder: two-layer GraphSAGE aggregating node and edge features
    from the territory graph.
  - Temporal attention: lightweight multi-head self-attention over a
    short look-back window of alert propagation states.
  - Prediction heads:
      * coverage_head: probability each commune correctly receives the alert
      * spillover_head: probability each commune receives an unintended alert
      * mask_head: probability each commune's alert is spatially masked

The model is trained with synthetic supervision derived from the
RFPropagationModel labels, enabling it to generalise across different
alert zones and topographic configurations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Minimal GraphSAGE layer (no torch-geometric required)
# ---------------------------------------------------------------------------

class SAGEConv(nn.Module):
    """
    Single GraphSAGE convolution layer.

    h_i' = MLP( concat(h_i, mean_{j∈N(i)} h_j) )

    Works with dense (N, F) node features and (2, E) edge index.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features * 2, out_features)
        self.norm = nn.LayerNorm(out_features)

    def forward(
        self,
        x: torch.Tensor,       # (N, F)
        edge_index: torch.Tensor,  # (2, E)
    ) -> torch.Tensor:
        """Return updated node features (N, out_features)."""
        src, dst = edge_index[0], edge_index[1]
        N = x.size(0)

        # Aggregate neighbour features (mean)
        agg = torch.zeros_like(x)
        counts = torch.zeros(N, 1, device=x.device)
        # Scatter-add
        agg.scatter_add_(0, dst.unsqueeze(1).expand(-1, x.size(1)), x[src])
        counts.scatter_add_(0, dst.unsqueeze(1), torch.ones(src.size(0), 1, device=x.device))
        counts = counts.clamp(min=1)
        agg = agg / counts

        h = torch.cat([x, agg], dim=-1)
        return self.norm(F.relu(self.linear(h)))


# ---------------------------------------------------------------------------
# Edge-feature-aware message passing
# ---------------------------------------------------------------------------

class EdgeAwareSAGEConv(nn.Module):
    """
    GraphSAGE augmented with edge features (e.g. propagation distance).

    Message from j→i: concat(h_j, e_ji)
    Aggregation: mean pooling of messages.
    Update: MLP(concat(h_i, agg_i))
    """

    def __init__(self, in_node_feat: int, in_edge_feat: int, out_features: int):
        super().__init__()
        msg_dim = in_node_feat + in_edge_feat
        self.linear = nn.Linear(in_node_feat + msg_dim, out_features)
        self.norm = nn.LayerNorm(out_features)

    def forward(
        self,
        x: torch.Tensor,           # (N, F_node)
        edge_index: torch.Tensor,  # (2, E)
        edge_attr: torch.Tensor,   # (E, F_edge)
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        N = x.size(0)

        # Build messages: (E, F_node + F_edge)
        messages = torch.cat([x[src], edge_attr], dim=-1)

        # Aggregate
        agg = torch.zeros(N, messages.size(1), device=x.device)
        counts = torch.zeros(N, 1, device=x.device)
        agg.scatter_add_(0, dst.unsqueeze(1).expand(-1, messages.size(1)), messages)
        counts.scatter_add_(0, dst.unsqueeze(1), torch.ones(src.size(0), 1, device=x.device))
        counts = counts.clamp(min=1)
        agg = agg / counts

        h = torch.cat([x, agg], dim=-1)
        return self.norm(F.relu(self.linear(h)))


# ---------------------------------------------------------------------------
# Temporal attention (reuses pattern from src.graph.temporal_attention)
# ---------------------------------------------------------------------------

class TemporalSelfAttention(nn.Module):
    """Multi-head self-attention over a (B, T, D) sequence → (B, D)."""

    def __init__(self, embed_dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) or (N, T, D) temporal node embeddings
        Returns:
            (B, D) pooled representation
        """
        out, _ = self.attn(x, x, x)
        return self.norm(out).mean(dim=1)


# ---------------------------------------------------------------------------
# Full st-GNN model
# ---------------------------------------------------------------------------

class TerritorySTGNN(nn.Module):
    """
    Spatio-Temporal GNN for TERRALERT territory coverage prediction.

    Input
    -----
    x_seq : (N, T, F_node)   — node features over T time steps
    edge_index : (2, E)       — static graph topology
    edge_attr  : (E, F_edge)  — static edge features (distance, etc.)

    Output
    ------
    coverage_prob  : (N,)  — P(node receives alert correctly)
    spillover_prob : (N,)  — P(node receives unintended alert)
    mask_prob      : (N,)  — P(node's alert is blocked)
    """

    def __init__(
        self,
        in_node_feat: int = 6,
        in_edge_feat: int = 1,
        hidden_dim: int = 64,
        temporal_dim: int = 64,
        num_heads: int = 4,
        n_gnn_layers: int = 2,
        seq_len: int = 5,
    ):
        super().__init__()
        self.seq_len = seq_len

        # Node feature projection
        self.node_proj = nn.Linear(in_node_feat, hidden_dim)

        # Edge-aware GNN layers
        self.gnn_layers = nn.ModuleList()
        for i in range(n_gnn_layers):
            del i  # layer index not needed; all layers share the same edge feature dim
            self.gnn_layers.append(
                EdgeAwareSAGEConv(hidden_dim, in_edge_feat, hidden_dim)
            )

        # Temporal attention
        self.temporal_attn = TemporalSelfAttention(hidden_dim, num_heads)

        # Prediction heads (shared body → 3 heads)
        self.coverage_head = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1)
        )
        self.spillover_head = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1)
        )
        self.mask_head = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(
        self,
        x_seq: torch.Tensor,       # (N, T, F_node)
        edge_index: torch.Tensor,  # (2, E)
        edge_attr: torch.Tensor,   # (E, F_edge)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        coverage_prob, spillover_prob, mask_prob : each (N,) in [0, 1]
        """
        N, T, _ = x_seq.shape

        # Process each time step through GNN, collect embeddings
        temporal_embeddings = []
        for t in range(T):
            h = self.node_proj(x_seq[:, t, :])  # (N, hidden_dim)
            for layer in self.gnn_layers:
                h = layer(h, edge_index, edge_attr)
            temporal_embeddings.append(h)

        # Stack: (N, T, hidden_dim)
        h_seq = torch.stack(temporal_embeddings, dim=1)

        # Temporal pooling via attention
        h_final = self.temporal_attn(h_seq)  # (N, hidden_dim)

        # Predict
        coverage = torch.sigmoid(self.coverage_head(h_final)).squeeze(-1)
        spillover = torch.sigmoid(self.spillover_head(h_final)).squeeze(-1)
        mask = torch.sigmoid(self.mask_head(h_final)).squeeze(-1)

        return coverage, spillover, mask

    def predict_single_timestep(
        self,
        x: torch.Tensor,           # (N, F_node)
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convenience wrapper for inference with a single snapshot."""
        x_seq = x.unsqueeze(1).expand(-1, self.seq_len, -1)
        return self.forward(x_seq, edge_index, edge_attr)
