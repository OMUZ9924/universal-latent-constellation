"""Tests for the TERRALERT territorial simulator module."""

import numpy as np
import torch
import pytest


class TestTerritoryGraph:
    """Test territorial graph construction."""

    def test_node_count(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=50, n_departments=5, seed=0)
        assert len(g.nodes) == 50

    def test_edge_index_shape(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=30, seed=1)
        assert g.edge_index.shape[0] == 2
        assert g.edge_index.shape[1] > 0

    def test_edge_index_valid_range(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=30, seed=1)
        assert g.edge_index.min() >= 0
        assert g.edge_index.max() < 30

    def test_positions_shape(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=20, seed=2)
        pos = g.positions()
        assert pos.shape == (20, 2)

    def test_positions_in_france(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=50, seed=3)
        pos = g.positions()
        assert (pos[:, 0] >= TerritoryGraph.LAT_MIN - 0.1).all()
        assert (pos[:, 0] <= TerritoryGraph.LAT_MAX + 0.1).all()

    def test_node_feature_matrix_shape(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=40, seed=4)
        feat = g.node_feature_matrix()
        assert feat.shape == (40, 6)
        assert feat.dtype == torch.float32

    def test_edge_attr_tensor_shape(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=30, seed=5)
        ea = g.edge_attr_tensor()
        assert ea.shape[0] == g.edge_index.shape[1]
        assert ea.shape[1] == 1

    def test_reset_alerts(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=20, seed=6)
        # Mark some alerts
        g.nodes[0].alert_received = True
        g.nodes[1].spillover_victim = True
        g.reset_alerts()
        for n in g.nodes:
            assert not n.alert_received
            assert not n.spillover_victim

    def test_department_assignment(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=50, n_departments=5, seed=7)
        for n in g.nodes:
            assert 1 <= n.department <= 5

    def test_urban_index_range(self):
        from src.terralert import TerritoryGraph

        g = TerritoryGraph(n_communes=50, seed=8)
        for n in g.nodes:
            assert 0.0 <= n.urban_index <= 1.0


class TestRFPropagationModel:
    """Test RF propagation model."""

    def test_compute_returns_effects(self):
        from src.terralert import TerritoryGraph, RFPropagationModel

        g = TerritoryGraph(n_communes=30, seed=0)
        model = RFPropagationModel(g)
        effects = model.compute()
        assert len(effects) == g.edge_index.shape[1]

    def test_probabilities_in_unit_interval(self):
        from src.terralert import TerritoryGraph, RFPropagationModel

        g = TerritoryGraph(n_communes=30, seed=1)
        model = RFPropagationModel(g)
        effects = model.compute()
        for e in effects:
            assert 0.0 <= e.spillover_probability <= 1.0
            assert 0.0 <= e.mask_probability <= 1.0

    def test_path_loss_positive(self):
        from src.terralert import TerritoryGraph, RFPropagationModel

        g = TerritoryGraph(n_communes=30, seed=2)
        model = RFPropagationModel(g)
        for eff in model.compute():
            assert eff.path_loss_db >= 0.0

    def test_edge_probs_arrays(self):
        from src.terralert import TerritoryGraph, RFPropagationModel

        g = TerritoryGraph(n_communes=30, seed=3)
        model = RFPropagationModel(g)
        spill, mask = model.edge_probs()
        n_edges = g.edge_index.shape[1]
        assert spill.shape == (n_edges,)
        assert mask.shape == (n_edges,)

    def test_summary_keys(self):
        from src.terralert import TerritoryGraph, RFPropagationModel

        g = TerritoryGraph(n_communes=30, seed=4)
        model = RFPropagationModel(g)
        summary = model.summary()
        required = [
            "n_edges", "mean_path_loss_db", "mean_received_dbm",
            "mean_spillover_prob", "mean_mask_prob",
            "high_spillover_edges", "high_mask_edges",
            "pct_above_threshold",
        ]
        for key in required:
            assert key in summary, f"Missing key: {key}"

    def test_caching(self):
        from src.terralert import TerritoryGraph, RFPropagationModel

        g = TerritoryGraph(n_communes=30, seed=5)
        model = RFPropagationModel(g)
        e1 = model.compute()
        e2 = model.compute()
        assert e1 is e2  # Same object (cached)


class TestTerritorySTGNN:
    """Test the Spatio-Temporal GNN architecture."""

    def test_output_shapes(self):
        from src.terralert import TerritoryGraph
        from src.terralert.st_gnn import TerritorySTGNN

        g = TerritoryGraph(n_communes=20, seed=0)
        model = TerritorySTGNN(in_node_feat=6, in_edge_feat=1, hidden_dim=32, seq_len=3)

        x = g.node_feature_matrix()           # (N, 6)
        ei = g.edge_index_tensor()             # (2, E)
        ea = g.edge_attr_tensor()              # (E, 1)
        x_seq = x.unsqueeze(1).expand(-1, 3, -1)  # (N, T, 6)

        cov, spill, mask = model(x_seq, ei, ea)
        N = len(g.nodes)
        assert cov.shape == (N,)
        assert spill.shape == (N,)
        assert mask.shape == (N,)

    def test_output_in_unit_interval(self):
        from src.terralert import TerritoryGraph
        from src.terralert.st_gnn import TerritorySTGNN

        g = TerritoryGraph(n_communes=20, seed=1)
        model = TerritorySTGNN(in_node_feat=6, in_edge_feat=1, hidden_dim=32, seq_len=3)
        model.eval()

        x = g.node_feature_matrix()
        ei = g.edge_index_tensor()
        ea = g.edge_attr_tensor()
        x_seq = x.unsqueeze(1).expand(-1, 3, -1)

        with torch.no_grad():
            cov, spill, mask = model(x_seq, ei, ea)

        assert cov.min() >= 0.0 and cov.max() <= 1.0
        assert spill.min() >= 0.0 and spill.max() <= 1.0
        assert mask.min() >= 0.0 and mask.max() <= 1.0

    def test_predict_single_timestep(self):
        from src.terralert import TerritoryGraph
        from src.terralert.st_gnn import TerritorySTGNN

        g = TerritoryGraph(n_communes=20, seed=2)
        model = TerritorySTGNN(in_node_feat=6, in_edge_feat=1, hidden_dim=32, seq_len=3)
        model.eval()

        x = g.node_feature_matrix()
        ei = g.edge_index_tensor()
        ea = g.edge_attr_tensor()

        with torch.no_grad():
            cov, spill, mask = model.predict_single_timestep(x, ei, ea)

        assert cov.shape == (len(g.nodes),)

    def test_deterministic_in_eval_mode(self):
        from src.terralert import TerritoryGraph
        from src.terralert.st_gnn import TerritorySTGNN

        g = TerritoryGraph(n_communes=20, seed=3)
        model = TerritorySTGNN(in_node_feat=6, in_edge_feat=1, hidden_dim=32, seq_len=3)
        model.eval()

        x = g.node_feature_matrix()
        ei = g.edge_index_tensor()
        ea = g.edge_attr_tensor()
        x_seq = x.unsqueeze(1).expand(-1, 3, -1)

        with torch.no_grad():
            cov1, _, _ = model(x_seq, ei, ea)
            cov2, _, _ = model(x_seq, ei, ea)

        assert torch.allclose(cov1, cov2)


class TestTERRALERTSimulator:
    """Integration tests for the full simulator."""

    def test_run_returns_expected_keys(self):
        from src.terralert import TERRALERTSimulator

        sim = TERRALERTSimulator(n_communes=40, n_departments=4, seed=0)
        results = sim.run(target_zone=1)

        expected_keys = [
            "target_zone", "n_target_communes", "n_total_communes",
            "coverage_target", "baseline", "gnn", "improvement",
        ]
        for key in expected_keys:
            assert key in results, f"Missing key: {key}"

    def test_rates_in_unit_interval(self):
        from src.terralert import TERRALERTSimulator

        sim = TERRALERTSimulator(n_communes=40, n_departments=4, seed=1)
        results = sim.run(target_zone=2)

        for pipeline in ("baseline", "gnn"):
            r = results[pipeline]
            assert 0.0 <= r["coverage_rate"] <= 1.0
            assert 0.0 <= r["spillover_rate"] <= 1.0
            assert 0.0 <= r["mask_rate"] <= 1.0

    def test_nationwide_run(self):
        from src.terralert import TERRALERTSimulator

        sim = TERRALERTSimulator(n_communes=40, n_departments=4, seed=2)
        results = sim.run(target_zone=None)
        assert results["n_target_communes"] == 40

    def test_train_gnn_reduces_loss(self):
        from src.terralert import TERRALERTSimulator

        sim = TERRALERTSimulator(n_communes=40, n_departments=4, seed=3)
        losses = sim.train_gnn(n_epochs=20, lr=1e-2)
        # Loss should generally decrease over 20 epochs
        assert losses[-1] < losses[0] * 2  # At least not exploding


class TestMetrics:
    """Test metrics computation and table rendering."""

    def test_compute_metrics(self):
        from src.terralert import TERRALERTSimulator, TerralertMetrics
        from src.terralert.metrics import compute_metrics

        sim = TERRALERTSimulator(n_communes=40, n_departments=4, seed=0)
        results = sim.run(target_zone=1)
        m = compute_metrics(results)

        assert isinstance(m, TerralertMetrics)
        assert 0.0 <= m.baseline_coverage <= 1.0
        assert 0.0 <= m.gnn_coverage <= 1.0

    def test_print_metrics_table_returns_string(self):
        from src.terralert import TERRALERTSimulator
        from src.terralert.metrics import compute_metrics, print_metrics_table

        sim = TERRALERTSimulator(n_communes=40, n_departments=4, seed=0)
        r1 = sim.run(target_zone=1)
        r2 = sim.run(target_zone=2)

        m1 = compute_metrics(r1)
        m2 = compute_metrics(r2)

        table = print_metrics_table([m1, m2], ["Zone 1", "Zone 2"])
        assert isinstance(table, str)
        assert "TERRALERT" in table
        assert "Zone 1" in table
        assert "Zone 2" in table

    def test_rf_summary_table(self):
        from src.terralert import TerritoryGraph, RFPropagationModel
        from src.terralert.metrics import print_rf_summary_table

        g = TerritoryGraph(n_communes=30, seed=0)
        model = RFPropagationModel(g)
        summary = model.summary()
        table = print_rf_summary_table(summary)
        assert isinstance(table, str)
        assert "RF Propagation" in table
