"""Tests for evaluation metrics."""

import torch
import pytest


class TestHashQuality:
    """Test hash quality metrics."""

    def test_cosine_similarity_identical(self):
        from src.evaluation.hash_quality import cosine_similarity

        h = torch.randn(128)
        h = h / h.norm()
        sim = cosine_similarity(h, h)
        assert torch.allclose(sim, torch.tensor([1.0]), atol=1e-5)

    def test_cosine_similarity_orthogonal(self):
        from src.evaluation.hash_quality import cosine_similarity

        h1 = torch.zeros(128)
        h1[0] = 1.0
        h2 = torch.zeros(128)
        h2[1] = 1.0
        sim = cosine_similarity(h1, h2)
        assert torch.allclose(sim, torch.tensor([0.0]), atol=1e-5)

    def test_similarity_matrix_shape(self):
        from src.evaluation.hash_quality import compute_similarity_matrix

        hashes = torch.randn(10, 128)
        sim = compute_similarity_matrix(hashes)
        assert sim.shape == (10, 10)

    def test_similarity_matrix_diagonal(self):
        from src.evaluation.hash_quality import compute_similarity_matrix

        hashes = torch.randn(10, 128)
        sim = compute_similarity_matrix(hashes)
        diag = torch.diag(sim)
        assert torch.allclose(diag, torch.ones(10), atol=1e-5)

    def test_collision_rate_output(self):
        from src.evaluation.hash_quality import hash_collision_rate

        hashes = torch.randn(20, 128)
        labels = torch.tensor([0] * 5 + [1] * 5 + [2] * 5 + [3] * 5)
        stats = hash_collision_rate(hashes, labels)

        assert "same_class_similarity_mean" in stats
        assert "diff_class_similarity_mean" in stats
        assert "collision_rate" in stats
        assert 0 <= stats["collision_rate"] <= 1


class TestBandwidthCalc:
    """Test bandwidth compression calculations."""

    def test_compression_ratio(self):
        from src.evaluation.bandwidth_calc import compression_ratio

        # Sentinel-2 patch: 12 × 64 × 64 × 2 = 98304 bytes
        # Hash: 128 × 4 = 512 bytes
        ratio = compression_ratio(98304, hash_dim=128, dtype_bytes=4)
        assert ratio > 0.99

    def test_hash_size(self):
        from src.evaluation.bandwidth_calc import hash_size

        assert hash_size(128, 4) == 512
        assert hash_size(128, 2) == 256
        assert hash_size(256, 4) == 1024

    def test_compression_report(self):
        from src.evaluation.bandwidth_calc import compression_report

        report = compression_report(hash_dim=128, data_type="sentinel2_tile")
        assert "COMPRESSION RATIO" in report
        assert "99." in report  # Should show 99.x%


class TestConstellationSimulator:
    """Test constellation consensus simulation."""

    def test_simulation_runs(self):
        from src.constellation.simulator import ConstellationSimulator

        sim = ConstellationSimulator(n_satellites=4, hash_dim=128)
        results = sim.run(duration_minutes=30, event_type="flood")

        assert "n_satellites" in results
        assert "consensus_time_seconds" in results
        assert "total_bytes_exchanged" in results
        assert "bandwidth_savings" in results

    def test_traditional_slower(self):
        from src.constellation.simulator import ConstellationSimulator

        sim = ConstellationSimulator(n_satellites=6, hash_dim=128)
        results = sim.run(duration_minutes=90, event_type="flood")

        if results["consensus_time_seconds"] is not None:
            assert results["traditional_latency_seconds"] > results["consensus_time_seconds"]

    def test_bandwidth_reduction(self):
        from src.constellation.simulator import ConstellationSimulator

        sim = ConstellationSimulator(n_satellites=6, hash_dim=128)
        results = sim.run(duration_minutes=90)

        savings = results["bandwidth_savings"]
        assert savings["semantic_bytes"] < savings["traditional_bytes"]
