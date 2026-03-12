"""
GraphSAGE-based encoder for semantic hashing.

Converts image patches into spatial graphs (superpixel nodes + spatial edges),
then applies GraphSAGE message passing to produce a graph-level hash vector.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool
from typing import Tuple


class PatchToGraph(nn.Module):
    """
    Converts a batch of image patches into PyG-compatible graph batches.

    Strategy: divide each patch into a regular grid of superpixels (sub-patches).
    Each superpixel becomes a node with features = flattened pixel values.
    Edges connect spatially adjacent superpixels (4-connectivity).
    """

    def __init__(self, in_channels: int, patch_size: int = 64, grid_size: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.grid_size = grid_size
        self.cell_size = patch_size // grid_size
        self.node_feat_dim = in_channels * self.cell_size * self.cell_size

        # Project raw superpixel features to a compact representation
        self.node_proj = nn.Sequential(
            nn.Linear(self.node_feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
        )

        # Precompute edge index for the grid (same for all patches)
        self._edge_index = self._build_grid_edges(grid_size)

    def _build_grid_edges(self, g: int) -> torch.Tensor:
        """Build 4-connected grid adjacency."""
        edges = []
        for r in range(g):
            for c in range(g):
                idx = r * g + c
                if c + 1 < g:
                    edges.append([idx, idx + 1])
                    edges.append([idx + 1, idx])
                if r + 1 < g:
                    edges.append([idx, idx + g])
                    edges.append([idx + g, idx])
        return torch.tensor(edges, dtype=torch.long).t()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C, H, W) image batch

        Returns:
            node_features: (B * num_nodes, feat_dim)
            edge_index: (2, num_edges_total)
            batch: (B * num_nodes,) batch assignment
        """
        B, C, H, W = x.shape
        g = self.grid_size
        cs = self.cell_size

        # Reshape into grid of superpixels
        # (B, C, g, cs, g, cs) → (B, g, g, C, cs, cs) → (B, g*g, C*cs*cs)
        x = x.unfold(2, cs, cs).unfold(3, cs, cs)  # (B, C, g, g, cs, cs)
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()  # (B, g, g, C, cs, cs)
        x = x.view(B, g * g, -1)  # (B, num_nodes, node_feat_dim)

        # Project features
        node_features = self.node_proj(x)  # (B, num_nodes, 128)
        node_features = node_features.view(B * g * g, -1)

        # Build batched edge index
        edge_index = self._edge_index.to(x.device)
        num_nodes = g * g
        batch_offsets = torch.arange(B, device=x.device).unsqueeze(1) * num_nodes
        edge_index_batched = []
        for b in range(B):
            edge_index_batched.append(edge_index + b * num_nodes)
        edge_index_batched = torch.cat(edge_index_batched, dim=1)

        # Batch vector
        batch = torch.arange(B, device=x.device).repeat_interleave(num_nodes)

        return node_features, edge_index_batched, batch


class GraphSAGEHashEncoder(nn.Module):
    """
    GraphSAGE encoder for semantic hashing.

    Pipeline:
      1. Image patch → spatial graph (PatchToGraph)
      2. 3-layer GraphSAGE message passing
      3. Global mean pooling → graph-level embedding
      4. MLP → 128-dim hash vector
    """

    def __init__(
        self,
        in_channels: int = 12,
        hash_dim: int = 128,
        patch_size: int = 64,
        grid_size: int = 8,
        hidden_dim: int = 256,
        num_sage_layers: int = 3,
    ):
        super().__init__()
        self.patch_to_graph = PatchToGraph(in_channels, patch_size, grid_size)

        node_feat_dim = 128  # Output of PatchToGraph node_proj

        # GraphSAGE layers
        self.sage_layers = nn.ModuleList()
        self.sage_norms = nn.ModuleList()
        dims = [node_feat_dim] + [hidden_dim] * num_sage_layers
        for i in range(num_sage_layers):
            self.sage_layers.append(SAGEConv(dims[i], dims[i + 1]))
            self.sage_norms.append(nn.LayerNorm(dims[i + 1]))

        # Hash projection head
        self.hash_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hash_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) image patch batch

        Returns:
            (B, hash_dim) hash vectors
        """
        node_feat, edge_index, batch = self.patch_to_graph(x)

        # GraphSAGE message passing
        h = node_feat
        for sage, norm in zip(self.sage_layers, self.sage_norms):
            h = sage(h, edge_index)
            h = norm(h)
            h = F.relu(h, inplace=True)

        # Global pooling: aggregate all node embeddings per graph
        graph_embed = global_mean_pool(h, batch)  # (B, hidden_dim)

        # Project to hash space
        return self.hash_head(graph_embed)
