"""
Tests for the TERRALERT FR-Alert territorial simulator module.

Tests follow the same style as the existing test suite (class-based, pytest).
All tests use synthetic data — no external files or network access required.
"""

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# RF Propagation
# ---------------------------------------------------------------------------


class TestRFPropagation:
    """Tests for physics-based RF path loss models."""

    def test_fspl_increases_with_distance(self):
        from src.terralert.rf_propagation import free_space_path_loss

        d = np.array([100.0, 1000.0, 10_000.0])
        fspl = free_space_path_loss(d, freq_mhz=800.0)
        assert fspl[0] < fspl[1] < fspl[2]

    def test_fspl_scalar(self):
        from src.terralert.rf_propagation import free_space_path_loss

        loss = free_space_path_loss(1000.0, 800.0)
        assert isinstance(float(loss), float)
        assert loss > 0

    def test_hata_urban_greater_than_fspl(self):
        """Hata urban loss should exceed free-space loss (extra clutter)."""
        from src.terralert.rf_propagation import (
            free_space_path_loss,
            hata_urban_path_loss,
        )

        d = 1000.0
        fspl = free_space_path_loss(d, 800.0)
        hata = hata_urban_path_loss(d, 800.0, environment="urban")
        assert hata > fspl

    def test_hata_urban_greater_suburban_greater_rural(self):
        """Urban path loss > suburban > rural for same distance."""
        from src.terralert.rf_propagation import hata_urban_path_loss

        d = 2000.0
        lu = hata_urban_path_loss(d, 800.0, environment="urban")
        ls = hata_urban_path_loss(d, 800.0, environment="suburban")
        lr = hata_urban_path_loss(d, 800.0, environment="rural")
        assert lu > ls > lr

    def test_hata_increases_with_distance(self):
        from src.terralert.rf_propagation import hata_urban_path_loss

        d = np.array([500.0, 1000.0, 5000.0])
        loss = hata_urban_path_loss(d, 800.0)
        assert loss[0] < loss[1] < loss[2]

    def test_building_attenuation_range(self):
        from src.terralert.rf_propagation import building_attenuation

        bd = np.linspace(0, 1, 11)
        atten = building_attenuation(bd, material_factor_db=15.0)
        assert float(atten[0]) == pytest.approx(0.0)
        assert float(atten[-1]) == pytest.approx(15.0)
        assert np.all(np.diff(atten) >= 0)

    def test_building_attenuation_clamps_above_one(self):
        from src.terralert.rf_propagation import building_attenuation

        atten = building_attenuation(5.0, material_factor_db=15.0)
        # density clamped to 1.0 → max attenuation = 15 dB
        assert float(atten) == pytest.approx(15.0)

    def test_received_power_decreases_with_distance(self):
        from src.terralert.rf_propagation import compute_received_power_dbm

        dist = np.array([100.0, 1000.0, 5000.0])
        power = compute_received_power_dbm(46.0, dist)
        assert np.all(np.diff(power) < 0)

    def test_received_power_shape(self):
        from src.terralert.rf_propagation import compute_received_power_dbm

        dist = np.linspace(100, 5000, 50)
        power = compute_received_power_dbm(46.0, dist)
        assert power.shape == (50,)

    def test_coverage_probability_midpoint(self):
        from src.terralert.rf_propagation import coverage_probability

        # At mean = threshold, P(coverage) should be 0.5
        p = coverage_probability(received_power_dbm=-90.0, threshold_dbm=-90.0)
        assert float(p) == pytest.approx(0.5, abs=1e-3)

    def test_coverage_probability_range(self):
        from src.terralert.rf_propagation import coverage_probability

        powers = np.array([-120.0, -100.0, -90.0, -80.0, -60.0])
        probs = coverage_probability(powers, threshold_dbm=-90.0)
        assert np.all(probs >= 0) and np.all(probs <= 1)
        assert np.all(np.diff(probs) > 0)

    def test_knife_edge_no_obstacle(self):
        from src.terralert.rf_propagation import knife_edge_diffraction_loss

        # Flat terrain: no diffraction loss
        profile = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        distances = np.array([0.0, 250.0, 500.0, 750.0, 1000.0])
        loss = knife_edge_diffraction_loss(profile, distances, 30.0, 1.5, 800.0)
        assert loss >= 0.0
        assert loss < 5.0  # negligible obstacle

    def test_knife_edge_high_obstacle(self):
        from src.terralert.rf_propagation import knife_edge_diffraction_loss

        # High mountain in the middle — significant diffraction loss
        profile = np.array([0.0, 0.0, 500.0, 0.0, 0.0])
        distances = np.array([0.0, 250.0, 500.0, 750.0, 1000.0])
        loss = knife_edge_diffraction_loss(profile, distances, 30.0, 1.5, 800.0)
        assert loss > 0.0

    def test_knife_edge_short_profile(self):
        from src.terralert.rf_propagation import knife_edge_diffraction_loss

        # Should return 0 for profile shorter than 3 points
        loss = knife_edge_diffraction_loss(
            np.array([0.0, 100.0]),
            np.array([0.0, 500.0]),
            30.0,
            1.5,
            800.0,
        )
        assert loss == 0.0


# ---------------------------------------------------------------------------
# Terrain Graph Builder
# ---------------------------------------------------------------------------


class TestTerrainGraphBuilder:
    """Tests for geospatial graph construction."""

    def test_synthetic_node_count(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        builder = TerrainGraphBuilder(grid_resolution=10)
        data = builder.from_synthetic()
        assert data.x.shape[0] == 100  # 10 × 10

    def test_synthetic_feature_dim(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        builder = TerrainGraphBuilder(grid_resolution=10)
        data = builder.from_synthetic()
        assert data.x.shape[1] == 5  # [elev, bd, eirp, x, y]

    def test_synthetic_features_in_range(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        builder = TerrainGraphBuilder(grid_resolution=10)
        data = builder.from_synthetic()
        assert data.x.min() >= 0.0
        assert data.x.max() <= 1.0

    def test_synthetic_edge_index_shape(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        builder = TerrainGraphBuilder(grid_resolution=10, radius_m=500.0)
        data = builder.from_synthetic(area_extent=(0, 0, 3000, 3000))
        assert data.edge_index.shape[0] == 2
        assert data.edge_index.shape[1] > 0

    def test_synthetic_edges_valid_indices(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        # Use area small enough that radius_m=1000 creates edges
        # (10 cells over 5 km → cell_size ~555 m < radius_m=1000 m)
        builder = TerrainGraphBuilder(grid_resolution=10, radius_m=1000.0)
        data = builder.from_synthetic(area_extent=(0, 0, 5000, 5000))
        if data.edge_index.numel() == 0:
            pytest.skip("No edges formed for this grid/radius combination")
        n_nodes = data.x.shape[0]
        assert int(data.edge_index.min()) >= 0
        assert int(data.edge_index.max()) < n_nodes

    def test_synthetic_extra_attributes(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        builder = TerrainGraphBuilder(grid_resolution=10)
        data = builder.from_synthetic()
        assert hasattr(data, "elevation")
        assert hasattr(data, "building_density")
        assert hasattr(data, "eirp_field")
        assert data.elevation.shape[0] == 100

    def test_synthetic_pos_shape(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        builder = TerrainGraphBuilder(grid_resolution=10)
        data = builder.from_synthetic()
        assert data.pos.shape == (100, 2)

    def test_build_graph_from_arrays(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        builder = TerrainGraphBuilder(grid_resolution=10)
        elevation = np.random.rand(10, 10).astype(np.float32) * 200
        building_density = np.random.rand(10, 10).astype(np.float32)
        data = builder.build_graph(elevation, building_density)
        assert data.x.shape == (100, 5)

    def test_different_grid_resolutions(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        for g in [5, 10, 20]:
            builder = TerrainGraphBuilder(grid_resolution=g)
            data = builder.from_synthetic()
            assert data.x.shape[0] == g * g

    def test_reproducibility(self):
        from src.terralert.terrain_graph import TerrainGraphBuilder

        builder = TerrainGraphBuilder(grid_resolution=10)
        d1 = builder.from_synthetic(seed=0)
        d2 = builder.from_synthetic(seed=0)
        assert torch.allclose(d1.x, d2.x)
        assert torch.allclose(d1.elevation, d2.elevation)


# ---------------------------------------------------------------------------
# TERRALERTModel (st-GNN)
# ---------------------------------------------------------------------------


class TestTERRALERTModel:
    """Tests for the spatio-temporal GNN."""

    def _make_data(self, n_nodes: int = 25, n_features: int = 5):
        """Create minimal synthetic PyG Data for testing."""
        from torch_geometric.data import Data

        x = torch.randn(n_nodes, n_features)
        # Simple ring topology
        src = torch.arange(n_nodes)
        dst = (src + 1) % n_nodes
        edge_index = torch.stack([
            torch.cat([src, dst]),
            torch.cat([dst, src]),
        ])
        return Data(x=x, edge_index=edge_index)

    def test_predict_single_shape(self):
        from src.terralert.st_gnn import TERRALERTModel

        model = TERRALERTModel(in_channels=5, hidden_dim=32, n_heads=4)
        data = self._make_data()
        with torch.no_grad():
            out = model.predict_single(data)
        assert out.shape == (25, 1)

    def test_output_in_unit_interval(self):
        from src.terralert.st_gnn import TERRALERTModel

        model = TERRALERTModel(in_channels=5, hidden_dim=32, n_heads=4)
        data = self._make_data()
        with torch.no_grad():
            out = model.predict_single(data)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_forward_shape_multi_timestep(self):
        from src.terralert.st_gnn import TERRALERTModel

        model = TERRALERTModel(in_channels=5, hidden_dim=32, n_heads=4)
        n_nodes = 25
        T = 3
        x_seq = torch.randn(T, n_nodes, 5)
        src = torch.arange(n_nodes)
        dst = (src + 1) % n_nodes
        edge_index = torch.stack([
            torch.cat([src, dst]),
            torch.cat([dst, src]),
        ])
        with torch.no_grad():
            out = model(x_seq, edge_index)
        assert out.shape == (n_nodes, 1)

    def test_spatial_encoder_shape(self):
        from src.terralert.st_gnn import SpatialRFEncoder

        encoder = SpatialRFEncoder(in_channels=5, hidden_dim=64, out_dim=64, n_heads=4)
        x = torch.randn(25, 5)
        src = torch.arange(25)
        dst = (src + 1) % 25
        edge_index = torch.stack([
            torch.cat([src, dst]), torch.cat([dst, src])
        ])
        with torch.no_grad():
            out = encoder(x, edge_index)
        assert out.shape == (25, 64)

    def test_predict_sequence(self):
        from src.terralert.st_gnn import TERRALERTModel
        from torch_geometric.data import Data

        model = TERRALERTModel(in_channels=5, hidden_dim=32, n_heads=4)
        src = torch.arange(10)
        dst = (src + 1) % 10
        edge_index = torch.stack([
            torch.cat([src, dst]), torch.cat([dst, src])
        ])
        seq = [Data(x=torch.randn(10, 5), edge_index=edge_index) for _ in range(3)]
        with torch.no_grad():
            out = model.predict_sequence(seq)
        assert out.shape == (10, 1)

    def test_deterministic_eval_mode(self):
        from src.terralert.st_gnn import TERRALERTModel

        model = TERRALERTModel(in_channels=5, hidden_dim=32, n_heads=4)
        model.eval()
        data = self._make_data()
        with torch.no_grad():
            o1 = model.predict_single(data)
            o2 = model.predict_single(data)
        assert torch.allclose(o1, o2)


# ---------------------------------------------------------------------------
# FR-Alert Simulator
# ---------------------------------------------------------------------------


class TestFRAlertSimulator:
    """Tests for the FR-Alert territorial simulator."""

    def _default_sim(self, grid=20):
        from src.terralert.alert_simulator import FRAlertSimulator

        return FRAlertSimulator(
            grid_resolution=grid,
            area_extent=(0.0, 0.0, 10_000.0, 10_000.0),
            coverage_threshold_dbm=-90.0,
        )

    def _default_config(self):
        from src.terralert.alert_simulator import Antenna, AlertZone

        antennas = [
            Antenna(3_000.0, 5_000.0, eirp_dbm=46.0),
            Antenna(7_000.0, 5_000.0, eirp_dbm=46.0),
        ]
        zone = AlertZone(2_000.0, 2_000.0, 8_000.0, 8_000.0)
        return antennas, zone

    def test_simulation_returns_two_results(self):
        sim = self._default_sim()
        antennas, zone = self._default_config()
        ph, gnn = sim.simulate(antennas, zone, use_gnn=True, seed=0)
        assert ph is not None
        assert gnn is not None

    def test_result_fields_present(self):
        sim = self._default_sim()
        antennas, zone = self._default_config()
        ph, _ = sim.simulate(antennas, zone, use_gnn=False, seed=0)
        assert 0.0 <= ph.coverage_rate <= 1.0
        assert 0.0 <= ph.spillover_rate <= 1.0
        assert 0.0 <= ph.gap_rate <= 1.0
        assert ph.n_total_nodes == 20 * 20

    def test_gap_rate_complement_coverage(self):
        """gap_rate + coverage_rate == 1 by definition."""
        sim = self._default_sim()
        antennas, zone = self._default_config()
        ph, _ = sim.simulate(antennas, zone, use_gnn=False, seed=0)
        assert ph.coverage_rate + ph.gap_rate == pytest.approx(1.0, abs=1e-6)

    def test_spillover_nodes_outside_zone(self):
        sim = self._default_sim()
        antennas, zone = self._default_config()
        ph, _ = sim.simulate(antennas, zone, use_gnn=False, seed=0)
        # Spillover nodes <= total covered nodes
        assert ph.n_spillover_nodes <= ph.n_covered_nodes

    def test_alert_zone_nodes_subset_of_total(self):
        sim = self._default_sim()
        antennas, zone = self._default_config()
        ph, _ = sim.simulate(antennas, zone, use_gnn=False, seed=0)
        assert ph.n_alert_zone_nodes <= ph.n_total_nodes

    def test_simulation_no_gnn(self):
        sim = self._default_sim()
        antennas, zone = self._default_config()
        ph, gnn = sim.simulate(antennas, zone, use_gnn=False, seed=0)
        # When use_gnn=False, gnn_result is the same object as physics
        assert gnn is ph

    def test_metrics_table_contains_key_phrases(self):
        sim = self._default_sim()
        antennas, zone = self._default_config()
        ph, gnn = sim.simulate(antennas, zone, use_gnn=True, seed=0)
        table = sim.print_metrics_table(ph, gnn)
        assert "Coverage Rate" in table
        assert "Spillover Rate" in table
        assert "Gap Rate" in table
        assert "TERRALERT" in table

    def test_simulation_single_antenna(self):
        from src.terralert.alert_simulator import Antenna, AlertZone

        sim = self._default_sim()
        antennas = [Antenna(5_000.0, 5_000.0, eirp_dbm=46.0)]
        zone = AlertZone(3_000.0, 3_000.0, 7_000.0, 7_000.0)
        ph, gnn = sim.simulate(antennas, zone, use_gnn=True, seed=42)
        assert ph.n_total_nodes == 20 * 20

    def test_simulation_reproducible(self):
        sim = self._default_sim()
        antennas, zone = self._default_config()
        ph1, _ = sim.simulate(antennas, zone, use_gnn=False, seed=7)
        ph2, _ = sim.simulate(antennas, zone, use_gnn=False, seed=7)
        assert ph1.coverage_rate == pytest.approx(ph2.coverage_rate)
        assert ph1.spillover_rate == pytest.approx(ph2.spillover_rate)
