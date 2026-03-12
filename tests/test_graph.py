"""Tests for graph construction and temporal attention."""

import torch
import numpy as np
import pytest


class TestPatchGraphConstructor:
    """Test image-to-graph conversion."""

    def test_grid_graph_output(self):
        from src.graph import PatchGraphConstructor

        constructor = PatchGraphConstructor(strategy="grid", grid_size=8)
        patch = np.random.randn(12, 64, 64).astype(np.float32)
        node_feat, edge_index, positions = constructor(patch)

        assert node_feat.shape == (64, 12)  # 8×8 = 64 nodes, 12 channels
        assert edge_index.shape[0] == 2
        assert positions.shape == (64, 2)

    def test_grid_graph_edge_count(self):
        from src.graph import PatchGraphConstructor

        constructor = PatchGraphConstructor(strategy="grid", grid_size=4)
        patch = np.random.randn(3, 64, 64).astype(np.float32)
        _, edge_index, _ = constructor(patch)

        # 4×4 grid, 4-connected: 2 * (3*4 + 3*4) = 48 edges (directed)
        assert edge_index.shape[1] == 48

    def test_node_features_valid(self):
        from src.graph import PatchGraphConstructor

        constructor = PatchGraphConstructor(strategy="grid", grid_size=4)
        patch = np.ones((3, 64, 64), dtype=np.float32) * 0.5
        node_feat, _, _ = constructor(patch)

        # All features should be ~0.5 since input is uniform
        assert np.allclose(node_feat, 0.5, atol=1e-5)


class TestTemporalAttention:
    """Test temporal attention mechanism."""

    def test_output_shape(self):
        from src.graph import TemporalAttention

        attn = TemporalAttention(embed_dim=256, num_heads=4)
        x = torch.randn(4, 5, 256)  # B=4, T=5, D=256
        out = attn(x)
        assert out.shape == (4, 256)

    def test_single_timestep(self):
        from src.graph import TemporalAttention

        attn = TemporalAttention(embed_dim=128, num_heads=4)
        x = torch.randn(2, 1, 128)  # T=1
        out = attn(x)
        assert out.shape == (2, 128)

    def test_different_sequence_lengths(self):
        from src.graph import TemporalAttention

        attn = TemporalAttention(embed_dim=128, num_heads=4)
        for T in [1, 3, 10, 20]:
            x = torch.randn(2, T, 128)
            out = attn(x)
            assert out.shape == (2, 128)
