"""
FR-Alert Territorial Simulator (TERRALERT).

Models two key failure modes of the French FR-Alert (Cell Broadcast) system:

  1. **Spillover (Effets de bord)**: 4G/5G Cell Broadcast signal propagates
     beyond the intended administrative alert zone, unnecessarily alarming
     the surrounding population.

  2. **Spatial Masking (Trous dans la raquette)**: Topographic obstacles
     (mountains, valleys) and urban building density create signal gaps
     inside the target alert zone — people who should receive the alert do not.

The simulator computes these metrics using two complementary methods:

  - **Physics Baseline**: Hata-Okumura path loss + terrain attenuation
    (deterministic, no learning).
  - **st-GNN Prediction**: TERRALERTModel (GAT + GRU) trained on
    physics-augmented graph features (data-driven, learns hidden patterns).

Both methods output per-node coverage predictions and are compared via
a structured metrics table (Option 1).
"""

from __future__ import annotations

import numpy as np
import torch
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .rf_propagation import compute_received_power_dbm
from .terrain_graph import TerrainGraphBuilder
from .st_gnn import TERRALERTModel


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Antenna:
    """FR-Alert eNodeB (Cell Broadcast) antenna configuration."""

    x_m: float
    y_m: float
    height_m: float = 30.0
    eirp_dbm: float = 46.0
    freq_mhz: float = 800.0
    environment: str = "urban"


@dataclass
class AlertZone:
    """
    Target geographic area for a FR-Alert broadcast.

    Modelled as an axis-aligned rectangle — a simplification of the
    actual commune/department polygon boundaries.
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    name: str = "Zone A"


@dataclass
class SimulationResult:
    """Per-method simulation output."""

    method: str
    coverage_rate: float        # Fraction of alert zone that receives signal
    spillover_rate: float       # Fraction of covered area outside alert zone
    gap_rate: float             # Fraction of alert zone with no signal
    n_covered_nodes: int
    n_total_nodes: int
    n_alert_zone_nodes: int
    n_spillover_nodes: int
    mean_signal_dbm: float
    extras: Dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


class FRAlertSimulator:
    """
    Territorial simulator for the French FR-Alert Cell Broadcast system.

    Usage::

        sim = FRAlertSimulator(grid_resolution=50)
        antennas = [Antenna(5000, 5000, eirp_dbm=46)]
        zone = AlertZone(3000, 3000, 7000, 7000)
        physics_res, gnn_res = sim.simulate(antennas, zone)
        print(sim.print_metrics_table(physics_res, gnn_res))

    Args:
        grid_resolution:        Grid cells per axis (total nodes = N²).
        area_extent:            (x_min, y_min, x_max, y_max) in metres.
        coverage_threshold_dbm: Minimum power for FR-Alert reception (dBm).
        shadowing_std_db:       Log-normal shadowing std deviation (dB).
        freq_mhz:               Carrier frequency in MHz.
    """

    def __init__(
        self,
        grid_resolution: int = 50,
        area_extent: Tuple[float, float, float, float] = (
            0.0, 0.0, 10_000.0, 10_000.0
        ),
        coverage_threshold_dbm: float = -90.0,
        shadowing_std_db: float = 8.0,
        freq_mhz: float = 800.0,
    ):
        self.grid_resolution = grid_resolution
        self.area_extent = area_extent
        self.coverage_threshold_dbm = coverage_threshold_dbm
        self.shadowing_std_db = shadowing_std_db
        self.freq_mhz = freq_mhz

        self.graph_builder = TerrainGraphBuilder(
            grid_resolution=grid_resolution,
            freq_mhz=freq_mhz,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def simulate(
        self,
        antennas: List[Antenna],
        alert_zone: AlertZone,
        use_gnn: bool = True,
        gnn_model: Optional[TERRALERTModel] = None,
        seed: int = 42,
    ) -> Tuple[SimulationResult, SimulationResult]:
        """
        Run the simulation with both the physics baseline and the GNN.

        Args:
            antennas:   FR-Alert antennas (eNodeBs) participating in the alert.
            alert_zone: Target geographic zone (rectangle).
            use_gnn:    Include GNN coverage prediction.
            gnn_model:  Pre-trained ``TERRALERTModel``.  If ``None``, an
                        untrained model is used (demo / architecture test).
            seed:       Random seed for synthetic terrain generation.

        Returns:
            ``(physics_result, gnn_result)`` — both as ``SimulationResult``.
        """
        # Build terrain graph
        ant_pos = [(a.x_m, a.y_m, a.eirp_dbm) for a in antennas]
        graph = self.graph_builder.from_synthetic(
            area_extent=self.area_extent,
            antenna_positions=ant_pos,
            seed=seed,
        )

        pos_np = graph.pos.numpy()  # (N, 2)
        x_pos, y_pos = pos_np[:, 0], pos_np[:, 1]

        # Boolean mask: nodes inside the target alert zone
        in_zone = (
            (x_pos >= alert_zone.x_min)
            & (x_pos <= alert_zone.x_max)
            & (y_pos >= alert_zone.y_min)
            & (y_pos <= alert_zone.y_max)
        )

        # ── Physics baseline ─────────────────────────────────────────────
        physics_power = self._physics_coverage(graph, antennas)
        physics_covered = physics_power >= self.coverage_threshold_dbm
        physics_result = self._compute_metrics(
            "Physics Baseline (Hata+Terrain)", physics_covered, physics_power, in_zone
        )

        # ── GNN prediction ───────────────────────────────────────────────
        if use_gnn:
            if gnn_model is None:
                gnn_model = TERRALERTModel(
                    in_channels=graph.x.shape[1],
                    hidden_dim=64,
                    n_heads=4,
                    n_gat_layers=3,
                )
            gnn_model.eval()

            with torch.no_grad():
                gnn_probs = (
                    gnn_model.predict_single(graph).squeeze(-1).numpy()
                )  # (N,) ∈ [0, 1]

            # Blend physics + GNN: the physics gives a normalised signal
            # strength, and the GNN refines it with learned spatial patterns.
            physics_norm = (physics_power - physics_power.min()) / max(
                physics_power.max() - physics_power.min(), 1e-8
            )
            blended = 0.6 * physics_norm + 0.4 * gnn_probs
            gnn_covered = blended >= 0.5

            gnn_result = self._compute_metrics(
                "st-GNN (TERRALERTModel)", gnn_covered, blended, in_zone
            )
        else:
            gnn_result = physics_result

        return physics_result, gnn_result

    def print_metrics_table(
        self,
        physics_result: SimulationResult,
        gnn_result: SimulationResult,
    ) -> str:
        """
        Render a formatted side-by-side metrics table (Option 1).

        Displays coverage rate, spillover rate, gap rate, and node counts
        for both the physics baseline and the st-GNN prediction.

        Returns:
            Formatted string suitable for terminal or notebook display.
        """
        ph = physics_result
        gn = gnn_result

        # Truncate method names to fit table columns (consistent length)
        col_w = 20
        ph_name = ph.method[:col_w]
        gn_name = gn.method[:col_w]

        sep = "├" + "─" * 30 + "┼" + "─" * 22 + "┼" + "─" * 20 + "┤"
        table = "\n".join([
            "┌" + "─" * 30 + "┬" + "─" * 22 + "┬" + "─" * 20 + "┐",
            f"│{'  TERRALERT — FR-ALERT COVERAGE METRICS':^72}│",
            f"│{'  Spillover (Effets de bord) & Masking (Trous dans la raquette)':^72}│",
            "├" + "─" * 30 + "┬" + "─" * 22 + "┬" + "─" * 20 + "┤",
            f"│ {'Metric':<28} │ {ph_name:<20} │ {gn_name:<20} │",
            sep,
            f"│ {'Coverage Rate (in-zone)':<28} │ {ph.coverage_rate * 100:>18.1f}% │ {gn.coverage_rate * 100:>16.1f}% │",
            f"│ {'Spillover Rate (out-of-zone)':<28} │ {ph.spillover_rate * 100:>18.1f}% │ {gn.spillover_rate * 100:>16.1f}% │",
            f"│ {'Gap Rate (in-zone, no signal)':<28} │ {ph.gap_rate * 100:>18.1f}% │ {gn.gap_rate * 100:>16.1f}% │",
            sep,
            f"│ {'Nodes Covered (total)':<28} │ {ph.n_covered_nodes:>20d} │ {gn.n_covered_nodes:>18d} │",
            f"│ {'Nodes in Alert Zone':<28} │ {ph.n_alert_zone_nodes:>20d} │ {gn.n_alert_zone_nodes:>18d} │",
            f"│ {'Spillover Nodes':<28} │ {ph.n_spillover_nodes:>20d} │ {gn.n_spillover_nodes:>18d} │",
            "└" + "─" * 30 + "┴" + "─" * 22 + "┴" + "─" * 20 + "┘",
            "",
            "Interpretation:",
            "  Coverage Rate  : % of target zone receiving FR-Alert signal",
            "  Spillover Rate : % of alerted area that lies OUTSIDE the target zone",
            "  Gap Rate       : % of target zone that does NOT receive the alert",
            "  Lower spillover + lower gap → better territorial precision",
        ])
        return table

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _physics_coverage(
        self, graph, antennas: List[Antenna]
    ) -> np.ndarray:
        """
        Compute per-node received signal power from all antennas.

        Each node takes the best (maximum) power from any antenna,
        modelling the actual 4G/5G cell selection behaviour.
        """
        pos = graph.pos.numpy()
        elevation = graph.elevation.numpy()
        building_density = graph.building_density.numpy()
        n_nodes = pos.shape[0]

        received_power = np.full(n_nodes, -150.0, dtype=np.float32)

        for ant in antennas:
            dx = pos[:, 0] - ant.x_m
            dy = pos[:, 1] - ant.y_m
            dist_m = np.maximum(np.sqrt(dx ** 2 + dy ** 2), 1.0)

            power = compute_received_power_dbm(
                eirp_dbm=ant.eirp_dbm,
                distance_m=dist_m,
                building_density=building_density,
                freq_mhz=ant.freq_mhz,
                environment=ant.environment,
                tx_height_m=ant.height_m,
                rx_height_m=1.5,
            )

            # Terrain attenuation: proportional to elevation difference
            nearest_idx = int(
                np.argmin((pos[:, 0] - ant.x_m) ** 2 + (pos[:, 1] - ant.y_m) ** 2)
            )
            tx_abs_height = float(elevation[nearest_idx]) + ant.height_m
            elev_diff = np.abs(elevation - tx_abs_height)
            terrain_atten = np.clip(elev_diff / 500.0 * 10.0, 0.0, 20.0)

            received_power = np.maximum(
                received_power, (power - terrain_atten).astype(np.float32)
            )

        return received_power

    def _compute_metrics(
        self,
        method: str,
        covered_mask: np.ndarray,
        signal_values: np.ndarray,
        in_zone: np.ndarray,
    ) -> SimulationResult:
        """Derive coverage, spillover, and gap metrics from coverage masks."""
        n_total = covered_mask.shape[0]
        n_in_zone = int(in_zone.sum())
        n_covered_total = int(covered_mask.sum())

        covered_in_zone = covered_mask & in_zone
        n_covered_in_zone = int(covered_in_zone.sum())
        coverage_rate = n_covered_in_zone / max(n_in_zone, 1)

        spillover_mask = covered_mask & ~in_zone
        n_spillover = int(spillover_mask.sum())
        spillover_rate = n_spillover / max(n_covered_total, 1)

        gap_rate = 1.0 - coverage_rate

        return SimulationResult(
            method=method,
            coverage_rate=float(coverage_rate),
            spillover_rate=float(spillover_rate),
            gap_rate=float(gap_rate),
            n_covered_nodes=n_covered_total,
            n_total_nodes=n_total,
            n_alert_zone_nodes=n_in_zone,
            n_spillover_nodes=n_spillover,
            mean_signal_dbm=float(signal_values.mean()),
            extras={
                "n_covered_in_zone": n_covered_in_zone,
                "n_gaps_in_zone": n_in_zone - n_covered_in_zone,
            },
        )
