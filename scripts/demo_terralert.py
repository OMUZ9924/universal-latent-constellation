#!/usr/bin/env python3
"""
TERRALERT — Territorial Simulator Demo for Professor Presentation.

Demonstrates the full TERRALERT pipeline:
  1. Territorial graph construction (synthetic French communes)
  2. RF propagation model (spillover + spatial masking effects)
  3. Spatio-Temporal GNN training on physics labels
  4. Comparison: physics baseline vs st-GNN predictions
  5. Metrics table (Option 1 + small metrics table)

Run:  python scripts/demo_terralert.py

References:
  - TERRALERT project (DOUVINET et al., Avignon Université)
  - FR-Alert system: Cell-Broadcast Emergency Alerting in France
  - Okumura-Hata / COST-231 path-loss models
  - PyTorch Geometric-style spatial message passing (self-contained)
"""

import sys
import os
import collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

print()
print("=" * 72)
print("  TERRALERT — Territorial Simulator for FR-Alert Coverage Analysis")
print("  Spillover Effect · Spatial Masking · st-GNN Prediction")
print("=" * 72)

# ── Step 1: Build the Territory Graph ────────────────────────────────────
print("\n[1/5] Building territorial graph (synthetic French communes)...")

from src.terralert import TerritoryGraph

graph = TerritoryGraph(n_communes=120, n_departments=12, seed=42, k_neighbors=6)

pos = graph.positions()
n_mountain_depts = max(1, graph.n_departments // 3)
mountain_depts = list(range(1, n_mountain_depts + 1))
urban_depts = list(range(graph.n_departments - n_mountain_depts + 1, graph.n_departments + 1))

print(f"  Communes:       {len(graph.nodes)}")
print(f"  Departments:    {graph.n_departments}")
print(f"  Graph edges:    {graph.edge_index.shape[1]}")
print(f"  Latitude range: {pos[:, 0].min():.2f}°N – {pos[:, 0].max():.2f}°N")
print(f"  Longitude range:{pos[:, 1].min():.2f}°E – {pos[:, 1].max():.2f}°E")
print(f"  Mountain depts: {mountain_depts}")
print(f"  Urban depts:    {urban_depts}")

# Department-level statistics
dept_stats = collections.defaultdict(lambda: {"n": 0, "elev": 0, "bs": 0, "urban": 0})
for n in graph.nodes:
    d = n.department
    dept_stats[d]["n"] += 1
    dept_stats[d]["elev"] += n.elevation_mean
    dept_stats[d]["bs"] += n.n_base_stations
    dept_stats[d]["urban"] += n.urban_index
for d in dept_stats:
    cnt = dept_stats[d]["n"]
    dept_stats[d]["elev"] /= cnt
    dept_stats[d]["bs"] /= cnt
    dept_stats[d]["urban"] /= cnt

print("\n  Dept profiles (mean elevation, mean BS count, urban index):")
for dept_id in sorted(dept_stats.keys()):
    s = dept_stats[dept_id]
    tag = " [mountain]" if dept_id in mountain_depts else (" [urban]" if dept_id in urban_depts else "")
    print(f"    Dept {dept_id:2d}: {s['n']:3d} communes  "
          f"elev={s['elev']:5.0f}m  BS={s['bs']:.1f}  urban={s['urban']:.2f}{tag}")

# ── Step 2: RF Propagation Model ─────────────────────────────────────────
print("\n[2/5] Computing RF propagation effects (Okumura-Hata inspired)...")

from src.terralert import RFPropagationModel
from src.terralert.metrics import print_rf_summary_table

rf_model = RFPropagationModel(graph)
effects = rf_model.compute()
rf_summary = rf_model.summary()

print(print_rf_summary_table(rf_summary))

worst_spill = sorted(effects, key=lambda e: e.spillover_probability, reverse=True)[:3]
worst_mask  = sorted(effects, key=lambda e: e.mask_probability, reverse=True)[:3]

print("\n  Highest spillover-risk edges:")
for e in worst_spill:
    sn = graph.nodes[e.src].name
    dn = graph.nodes[e.dst].name
    print(f"    {sn} → {dn}  P(spill)={e.spillover_probability:.3f}  dist={e.distance_km:.1f}km")

print("\n  Highest spatial-masking edges:")
for e in worst_mask:
    sn = graph.nodes[e.src].name
    dn = graph.nodes[e.dst].name
    print(f"    {sn} → {dn}  P(mask)={e.mask_probability:.3f}  terrain_att={e.terrain_attenuation_db:.1f}dB")

# ── Step 3: Train the st-GNN ─────────────────────────────────────────────
print("\n[3/5] Training Spatio-Temporal GNN on physics + spatial-context labels...")

from src.terralert import TERRALERTSimulator

sim = TERRALERTSimulator(n_communes=120, n_departments=12, seed=42)
losses = sim.train_gnn(n_epochs=80, lr=3e-3)

print(f"  Initial loss: {losses[0]:.4f}")
print(f"  Final loss:   {losses[-1]:.4f}")
print(f"  Reduction:    {(1 - losses[-1] / losses[0]) * 100:.1f}%")

# ── Step 4: Run Simulations ───────────────────────────────────────────────
print("\n[4/5] Running FR-Alert simulations (baseline vs st-GNN)...")

# Scenario A: urban department → shows SPILLOVER problem
# Urban BS have large coverage areas that leak into adjacent zones
urban_dept = urban_depts[-1]
results_a = sim.run(target_zone=urban_dept, coverage_target=0.90)
print(sim.print_report(results_a))

# Scenario B: mountain department → shows SPATIAL MASKING problem
# Mountain terrain blocks RF signal, leaving communes unreachable
alpine_dept = mountain_depts[0]
results_b = sim.run(target_zone=alpine_dept, coverage_target=0.90)
print(sim.print_report(results_b))

# Scenario C: nationwide alert → combined effect
results_c = sim.run(target_zone=None, coverage_target=0.95)
print(sim.print_report(results_c))

# ── Step 5: Metrics Table ─────────────────────────────────────────────────
print("\n[5/5] Metrics summary table (Option 1 + small metrics table)...")

from src.terralert.metrics import compute_metrics, print_metrics_table

metrics_a = compute_metrics(results_a)
metrics_b = compute_metrics(results_b)
metrics_c = compute_metrics(results_c)

table = print_metrics_table(
    [metrics_a, metrics_b, metrics_c],
    [f"Dept {urban_dept} (urban/spillover)", f"Dept {alpine_dept} (mountain/mask)", "Nationwide"],
)
print(table)

# ── Summary ───────────────────────────────────────────────────────────────
print()
print("=" * 72)
print("  DEMO COMPLETE — Key Findings")
print("=" * 72)
print(f"""
  Territory Graph:
  ├── {len(graph.nodes)} communes · {graph.n_departments} departments
  └── {graph.edge_index.shape[1]} spatial adjacency edges

  RF Propagation Physics Model:
  ├── Mean path loss: {rf_summary['mean_path_loss_db']:.1f} dB
  ├── {rf_summary['pct_above_threshold']:.1f}% of edges above alert threshold
  ├── {rf_summary['high_spillover_edges']} high-spillover edges  (P > 0.5)
  └── {rf_summary['high_mask_edges']} high-masking edges     (P > 0.5)

  Dept {urban_dept} (urban/spillover scenario):
  ├── Coverage:   {metrics_a.baseline_coverage * 100:.1f}% → {metrics_a.gnn_coverage * 100:.1f}% (Δ{metrics_a.coverage_improvement * 100:+.1f}%)
  ├── Spillover:  {metrics_a.baseline_spillover * 100:.1f}% → {metrics_a.gnn_spillover * 100:.1f}%
  └── Masking:    {metrics_a.baseline_mask * 100:.1f}% → {metrics_a.gnn_mask * 100:.1f}%

  Dept {alpine_dept} (mountain/masking scenario):
  ├── Coverage:   {metrics_b.baseline_coverage * 100:.1f}% → {metrics_b.gnn_coverage * 100:.1f}%
  ├── Spillover:  {metrics_b.baseline_spillover * 100:.1f}% → {metrics_b.gnn_spillover * 100:.1f}%
  └── Masking:    {metrics_b.baseline_mask * 100:.1f}% → {metrics_b.gnn_mask * 100:.1f}%

  Nationwide alert:
  ├── Coverage:   {metrics_c.baseline_coverage * 100:.1f}% → {metrics_c.gnn_coverage * 100:.1f}%
  ├── Spillover:  {metrics_c.baseline_spillover * 100:.1f}% → {metrics_c.gnn_spillover * 100:.1f}%
  └── Masking:    {metrics_c.baseline_mask * 100:.1f}% → {metrics_c.gnn_mask * 100:.1f}%

  Next steps:
  1. Integrate real IGN/INSEE commune shapefile via GeoPandas
  2. Load SRTM DEM tiles via Rasterio for true terrain attenuation
  3. Connect to ANFR base-station database (opendata.anfr.fr)
  4. Full st-GNN training on historical FR-Alert campaign data
""")
