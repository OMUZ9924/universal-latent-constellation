"""
Patch Graph Constructor — converts satellite image patches into
spatial graphs suitable for GNN processing.

Supports two strategies:
  - "grid": Regular grid of sub-patches (fast, deterministic)
  - "slic": SLIC superpixel segmentation (adaptive, preserves boundaries)
"""

import torch
import numpy as np
from typing import Tuple, Optional


class PatchGraphConstructor:
    """
    Converts image patches to graphs.

    Nodes = spatial regions (grid cells or superpixels)
    Edges = spatial adjacency (4-connected or radius-based)
    Features = mean spectral values per region
    """

    def __init__(
        self,
        strategy: str = "grid",
        grid_size: int = 8,
        n_superpixels: int = 64,
        connectivity: str = "4-connected",
    ):
        self.strategy = strategy
        self.grid_size = grid_size
        self.n_superpixels = n_superpixels
        self.connectivity = connectivity

    def __call__(
        self, patch: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Convert a single patch to a graph.

        Args:
            patch: (C, H, W) numpy array

        Returns:
            node_features: (num_nodes, C) mean spectral features per node
            edge_index: (2, num_edges) adjacency pairs
            positions: (num_nodes, 2) centroid positions (row, col)
        """
        if self.strategy == "grid":
            return self._grid_graph(patch)
        elif self.strategy == "slic":
            return self._slic_graph(patch)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _grid_graph(
        self, patch: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        C, H, W = patch.shape
        g = self.grid_size
        ch, cw = H // g, W // g

        node_features = []
        positions = []
        for r in range(g):
            for c in range(g):
                cell = patch[:, r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
                node_features.append(cell.mean(axis=(1, 2)))
                positions.append([r * ch + ch / 2, c * cw + cw / 2])

        node_features = np.stack(node_features)
        positions = np.array(positions)

        # Build edges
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
                # 8-connected adds diagonals
                if self.connectivity == "8-connected":
                    if r + 1 < g and c + 1 < g:
                        edges.append([idx, idx + g + 1])
                        edges.append([idx + g + 1, idx])
                    if r + 1 < g and c - 1 >= 0:
                        edges.append([idx, idx + g - 1])
                        edges.append([idx + g - 1, idx])

        edge_index = np.array(edges).T if edges else np.zeros((2, 0), dtype=np.int64)
        return node_features, edge_index, positions

    def _slic_graph(
        self, patch: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """SLIC superpixel graph construction."""
        try:
            from skimage.segmentation import slic
            from skimage.measure import regionprops
        except ImportError:
            raise ImportError("scikit-image is required for SLIC strategy")

        C, H, W = patch.shape
        # SLIC expects (H, W, C) and works on 3-channel RGB-like input
        img = patch[:3].transpose(1, 2, 0)  # Use first 3 bands
        img_norm = (img - img.min()) / (img.max() - img.min() + 1e-8)

        segments = slic(
            img_norm,
            n_segments=self.n_superpixels,
            compactness=10,
            start_label=0,
        )

        n_nodes = segments.max() + 1
        node_features = np.zeros((n_nodes, C))
        positions = np.zeros((n_nodes, 2))

        for seg_id in range(n_nodes):
            mask = segments == seg_id
            for c in range(C):
                node_features[seg_id, c] = patch[c][mask].mean()
            ys, xs = np.where(mask)
            positions[seg_id] = [ys.mean(), xs.mean()]

        # Build adjacency from segment boundaries
        edges = set()
        for r in range(H - 1):
            for c in range(W - 1):
                s = segments[r, c]
                if segments[r + 1, c] != s:
                    edge = tuple(sorted([s, segments[r + 1, c]]))
                    edges.add(edge)
                if segments[r, c + 1] != s:
                    edge = tuple(sorted([s, segments[r, c + 1]]))
                    edges.add(edge)

        edge_list = []
        for u, v in edges:
            edge_list.append([u, v])
            edge_list.append([v, u])

        edge_index = (
            np.array(edge_list).T if edge_list else np.zeros((2, 0), dtype=np.int64)
        )
        return node_features, edge_index, positions
