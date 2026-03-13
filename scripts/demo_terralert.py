"""
TERRALERT Demo — FR-Alert Coverage Simulation (Option 1 + Metrics Table).

This script demonstrates the TERRALERT territorial simulator for the
French FR-Alert (Cell Broadcast) system.  It addresses two key failure
modes of current deployments:

  - Spillover (Effets de bord)   : signal leaks beyond the target zone
  - Spatial Masking (Trous dans la raquette): terrain creates signal gaps

SCENARIO
--------
A 10 × 10 km area in a mixed urban/hilly environment.
Two FR-Alert antennas (eNodeBs) serve an alert zone covering the central
40% of the area.  The terrain is a synthetic DEM (superposition of
Gaussian hills) and the building density is a spatially-correlated
random field.

Both the physics baseline (Hata-Okumura + terrain diffraction) and the
spatio-temporal GNN (TERRALERTModel) are run in parallel and their
coverage metrics are printed side-by-side.

Usage:
    python scripts/demo_terralert.py
"""

import sys
import os

# Allow running from project root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from src.terralert import (
    FRAlertSimulator,
    Antenna,
    AlertZone,
    TERRALERTModel,
    TerrainGraphBuilder,
    coverage_probability,
    hata_urban_path_loss,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

AREA_EXTENT = (0.0, 0.0, 10_000.0, 10_000.0)  # 10 km × 10 km (metres)
GRID_RESOLUTION = 50                            # 50×50 = 2 500 nodes
FREQ_MHZ = 800.0                                # FR-Alert typical band
COVERAGE_THRESHOLD_DBM = -90.0                  # 4G/5G Cell Broadcast threshold
SHADOWING_STD_DB = 8.0                          # Log-normal outdoor shadowing
SEED = 42


# ---------------------------------------------------------------------------
# Helper: print section header
# ---------------------------------------------------------------------------

def _header(text: str) -> None:
    width = 72
    print("\n" + "═" * width)
    print(f"  {text}")
    print("═" * width)


# ---------------------------------------------------------------------------
# Section 1 — RF Physics summary
# ---------------------------------------------------------------------------

def demo_rf_physics() -> None:
    """Print a table of path loss values at various distances."""
    _header("1 / RF PHYSICS BASELINE — Hata-Okumura Path Loss at 800 MHz")

    distances = [100, 500, 1_000, 2_000, 5_000, 10_000]
    eirp_dbm = 46.0  # Typical FR-Alert eNodeB EIRP

    print(f"\n  EIRP = {eirp_dbm} dBm,  Freq = {FREQ_MHZ} MHz,  h_base = 30 m\n")
    print(f"  {'Distance (m)':>14}  {'Path Loss (dB)':>16}  {'Rx Power (dBm)':>16}  {'Coverage P':>12}")
    print("  " + "-" * 64)

    for d in distances:
        pl = hata_urban_path_loss(float(d), FREQ_MHZ, h_base_m=30.0, environment="urban")
        rx = eirp_dbm - float(pl)
        cov_p = coverage_probability(rx, COVERAGE_THRESHOLD_DBM, SHADOWING_STD_DB)
        print(f"  {d:>14,}  {pl:>16.1f}  {rx:>16.1f}  {float(cov_p):>12.3f}")

    print()


# ---------------------------------------------------------------------------
# Section 2 — Terrain graph inspection
# ---------------------------------------------------------------------------

def demo_terrain_graph() -> None:
    """Build a synthetic terrain graph and show key statistics."""
    _header("2 / TERRAIN GRAPH — Geospatial Graph Statistics")

    builder = TerrainGraphBuilder(
        grid_resolution=GRID_RESOLUTION,
        freq_mhz=FREQ_MHZ,
    )
    data = builder.from_synthetic(
        area_extent=AREA_EXTENT,
        seed=SEED,
    )

    n_nodes = data.x.shape[0]
    n_edges = data.edge_index.shape[1]
    elev = data.elevation.numpy()
    bd = data.building_density.numpy()

    print(f"\n  Nodes            : {n_nodes:,}  ({GRID_RESOLUTION}×{GRID_RESOLUTION} grid)")
    print(f"  Edges (directed) : {n_edges:,}  (spatial proximity)")
    print(f"  Avg degree       : {n_edges / n_nodes:.1f}")
    print(f"\n  Elevation  — min: {elev.min():.1f} m,  max: {elev.max():.1f} m,  "
          f"mean: {elev.mean():.1f} m")
    print(f"  Bldg density — min: {bd.min():.3f},  max: {bd.max():.3f},  "
          f"mean: {bd.mean():.3f}")
    print(f"\n  Node feature matrix shape : {tuple(data.x.shape)}")
    print(f"  Features : [elevation_norm, building_density, "
          f"eirp_influence, x_norm, y_norm]")
    print()


# ---------------------------------------------------------------------------
# Section 3 — Model architecture summary
# ---------------------------------------------------------------------------

def demo_model_architecture() -> None:
    """Instantiate the st-GNN and show parameter count."""
    _header("3 / st-GNN ARCHITECTURE — TERRALERTModel")

    model = TERRALERTModel(
        in_channels=5,
        hidden_dim=64,
        n_heads=4,
        n_gat_layers=3,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n  Model             : TERRALERTModel (GAT + GRU)")
    print(f"  Spatial encoder   : 3-layer GATConv (4 heads, hidden_dim=64)")
    print(f"  Temporal module   : 2-layer GRU (hidden_dim=64)")
    print(f"  Coverage head     : MLP → sigmoid")
    print(f"\n  Total parameters  : {total_params:,}")
    print(f"  Trainable params  : {trainable:,}")
    print(f"  Model size (fp32) : ~{total_params * 4 / 1024:.1f} KB")
    print()


# ---------------------------------------------------------------------------
# Section 4 — Option 1: Simulation + Metrics Table
# ---------------------------------------------------------------------------

def demo_simulation_metrics_table() -> None:
    """Run the full simulation and print the Option 1 metrics table."""
    _header("4 / FR-ALERT SIMULATION — Option 1: Coverage Metrics Table")

    # Define the alert scenario
    antennas = [
        Antenna(
            x_m=3_000.0, y_m=5_000.0,
            height_m=30.0, eirp_dbm=46.0,
            freq_mhz=FREQ_MHZ, environment="urban",
        ),
        Antenna(
            x_m=7_000.0, y_m=5_000.0,
            height_m=30.0, eirp_dbm=46.0,
            freq_mhz=FREQ_MHZ, environment="urban",
        ),
    ]
    alert_zone = AlertZone(
        x_min=2_000.0, y_min=2_000.0,
        x_max=8_000.0, y_max=8_000.0,
        name="Zone Centre-Ville",
    )

    print(f"\n  Alert zone   : {alert_zone.name}  "
          f"({alert_zone.x_min/1000:.0f}–{alert_zone.x_max/1000:.0f} km × "
          f"{alert_zone.y_min/1000:.0f}–{alert_zone.y_max/1000:.0f} km)")
    print(f"  Antennas     : {len(antennas)}  (EIRP = 46 dBm each, {FREQ_MHZ} MHz)")
    print(f"  Grid         : {GRID_RESOLUTION}×{GRID_RESOLUTION} nodes over "
          f"{int(AREA_EXTENT[2]/1000)} × {int(AREA_EXTENT[3]/1000)} km")
    print(f"  Threshold    : {COVERAGE_THRESHOLD_DBM} dBm")
    print()

    # Instantiate and run simulator
    sim = FRAlertSimulator(
        grid_resolution=GRID_RESOLUTION,
        area_extent=AREA_EXTENT,
        coverage_threshold_dbm=COVERAGE_THRESHOLD_DBM,
        shadowing_std_db=SHADOWING_STD_DB,
        freq_mhz=FREQ_MHZ,
    )

    print("  Running simulation … ", end="", flush=True)
    physics_result, gnn_result = sim.simulate(
        antennas=antennas,
        alert_zone=alert_zone,
        use_gnn=True,
        seed=SEED,
    )
    print("done.")
    print()

    # Print the metrics table (Option 1)
    table = sim.print_metrics_table(physics_result, gnn_result)
    print(table)

    # Key takeaways
    print("\n  KEY FINDINGS")
    print("  ─────────────────────────────────────────────────────────────")
    _pct = lambda v: f"{v * 100:.1f}%"
    print(f"  Physics spillover : {_pct(physics_result.spillover_rate)}  "
          f"→ {physics_result.n_spillover_nodes} nodes alerted outside zone")
    print(f"  Physics gaps      : {_pct(physics_result.gap_rate)}  "
          f"→ {physics_result.extras['n_gaps_in_zone']} nodes missed inside zone")
    print(f"  GNN spillover     : {_pct(gnn_result.spillover_rate)}  "
          f"→ {gnn_result.n_spillover_nodes} nodes alerted outside zone")
    print(f"  GNN gaps          : {_pct(gnn_result.gap_rate)}  "
          f"→ {gnn_result.extras['n_gaps_in_zone']} nodes missed inside zone")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║   TERRALERT — FR-Alert Territorial Simulator                         ║")
    print("║   Solving Spillover (Effets de bord) &                               ║")
    print("║   Spatial Masking (Trous dans la raquette)                           ║")
    print("║   via Physics-Informed Spatio-Temporal GNNs                          ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")

    demo_rf_physics()
    demo_terrain_graph()
    demo_model_architecture()
    demo_simulation_metrics_table()

    print("═" * 72)
    print("  Demo complete.")
    print()
