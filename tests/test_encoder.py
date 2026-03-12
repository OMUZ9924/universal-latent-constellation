"""Tests for semantic hash encoders."""

import torch
import pytest


class TestCNNHashEncoder:
    """Test the CNN autoencoder baseline."""

    def test_output_shape(self):
        from src.encoder import SemanticHashEncoder

        encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, backbone="cnn")
        x = torch.randn(4, 12, 64, 64)
        h = encoder(x)
        assert h.shape == (4, 128)

    def test_output_normalized(self):
        from src.encoder import SemanticHashEncoder

        encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, backbone="cnn")
        x = torch.randn(4, 12, 64, 64)
        h = encoder(x)
        norms = torch.norm(h, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_encode_method(self):
        from src.encoder import SemanticHashEncoder

        encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, backbone="cnn")
        x = torch.randn(4, 12, 64, 64)
        h = encoder.encode(x)
        assert h.shape == (4, 128)

    def test_single_patch_encode(self):
        from src.encoder import SemanticHashEncoder

        encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, backbone="cnn")
        x = torch.randn(12, 64, 64)  # No batch dim
        h = encoder.encode(x)
        assert h.shape == (1, 128)

    def test_different_hash_dims(self):
        from src.encoder import SemanticHashEncoder

        for dim in [64, 128, 256]:
            encoder = SemanticHashEncoder(in_channels=12, hash_dim=dim, backbone="cnn")
            x = torch.randn(2, 12, 64, 64)
            h = encoder(x)
            assert h.shape == (2, dim)

    def test_autoencoder_reconstruction(self):
        from src.encoder.autoencoder import CNNHashEncoder

        ae = CNNHashEncoder(in_channels=12, hash_dim=128)
        x = torch.randn(2, 12, 64, 64)
        h, x_recon = ae.forward_full(x)
        assert h.shape == (2, 128)
        assert x_recon.shape == x.shape

    def test_hash_size_bytes(self):
        from src.encoder import SemanticHashEncoder

        encoder = SemanticHashEncoder(hash_dim=128)
        assert encoder.hash_size_bytes() == 512

    def test_compression_ratio(self):
        from src.encoder import SemanticHashEncoder

        encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, patch_size=64)
        ratio = encoder.compression_ratio()
        assert ratio > 0.99  # Should be > 99% compression


class TestGraphSAGEEncoder:
    """Test the GraphSAGE-based encoder."""

    def test_output_shape(self):
        from src.encoder import SemanticHashEncoder

        encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, backbone="graphsage")
        x = torch.randn(4, 12, 64, 64)
        h = encoder(x)
        assert h.shape == (4, 128)

    def test_output_normalized(self):
        from src.encoder import SemanticHashEncoder

        encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, backbone="graphsage")
        x = torch.randn(2, 12, 64, 64)
        h = encoder(x)
        norms = torch.norm(h, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_deterministic(self):
        from src.encoder import SemanticHashEncoder

        encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, backbone="graphsage")
        encoder.eval()
        x = torch.randn(2, 12, 64, 64)
        with torch.no_grad():
            h1 = encoder(x)
            h2 = encoder(x)
        assert torch.allclose(h1, h2)
