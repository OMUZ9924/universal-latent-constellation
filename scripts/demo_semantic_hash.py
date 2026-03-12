#!/usr/bin/env python3
"""
End-to-end demo of the Universal Latent Constellation framework.

This script demonstrates:
  1. Synthetic satellite data generation (optical + SAR)
  2. Semantic hash encoding (CNN baseline)
  3. Hash quality evaluation
  4. Cross-modal alignment
  5. Bandwidth compression analysis
  6. Constellation consensus simulation
  7. Visualization outputs

Run:  python scripts/demo_semantic_hash.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np

print("=" * 70)
print("  UNIVERSAL LATENT CONSTELLATION — End-to-End Demo")
print("  Cross-Modal Semantic Sync for Zero-Downlink Global Awareness")
print("=" * 70)

# ─── Step 1: Generate Synthetic Data ─────────────────────────────────────
print("\n[1/7] Generating synthetic satellite data...")

from src.data.synthetic import generate_synthetic_patches, generate_paired_patches

# Single-modal optical data
optical_patches, optical_labels, class_names = generate_synthetic_patches(
    n_patches=200, patch_size=64, n_channels=12, n_classes=4, seed=42
)
print(f"  Optical patches: {optical_patches.shape}")
print(f"  Classes: {class_names}")

# Paired optical + SAR data
opt_paired, sar_paired, pair_labels = generate_paired_patches(
    n_pairs=100, patch_size=64, optical_channels=12, sar_channels=2
)
print(f"  Paired optical: {opt_paired.shape}")
print(f"  Paired SAR:     {sar_paired.shape}")

# ─── Step 2: Encode to Semantic Hashes ───────────────────────────────────
print("\n[2/7] Encoding patches to 128-dim semantic hashes...")

from src.encoder import SemanticHashEncoder

encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, backbone="cnn")
encoder.eval()

with torch.no_grad():
    hashes = encoder.encode(optical_patches)

print(f"  Input shape:  {optical_patches.shape}")
print(f"  Output shape: {hashes.shape}")
print(f"  Hash size:    {encoder.hash_size_bytes()} bytes")
print(f"  Compression:  {encoder.compression_ratio() * 100:.4f}%")

# ─── Step 3: Evaluate Hash Quality ──────────────────────────────────────
print("\n[3/7] Evaluating hash quality...")

from src.evaluation.hash_quality import (
    hash_collision_rate,
    discriminability_score,
    hash_entropy,
    cosine_similarity,
)

stats = hash_collision_rate(hashes, optical_labels)
print(f"  Same-class similarity:  {stats['same_class_similarity_mean']:.4f} ± {stats['same_class_similarity_std']:.4f}")
print(f"  Diff-class similarity:  {stats['diff_class_similarity_mean']:.4f} ± {stats['diff_class_similarity_std']:.4f}")
print(f"  Collision rate:         {stats['collision_rate']:.6f} ({stats['n_collisions']} / {stats['n_diff_pairs']})")
print(f"  Discriminability:       {discriminability_score(hashes, optical_labels):.4f}")
print(f"  Hash entropy:           {hash_entropy(hashes):.4f} bits/dim")

# Show some pairwise comparisons
print("\n  Sample similarities:")
for i in range(0, 8, 2):
    sim = cosine_similarity(hashes[i], hashes[i + 1]).item()
    l1, l2 = class_names[optical_labels[i]], class_names[optical_labels[i + 1]]
    match = "SAME" if optical_labels[i] == optical_labels[i + 1] else "DIFF"
    print(f"    patch[{i}] ({l1}) vs patch[{i+1}] ({l2}): sim={sim:.4f} [{match}]")

# ─── Step 4: Cross-Modal Alignment ──────────────────────────────────────
print("\n[4/7] Cross-modal alignment (optical ↔ SAR)...")

# Encode optical and SAR independently (before alignment)
opt_encoder = SemanticHashEncoder(in_channels=12, hash_dim=128, backbone="cnn")
sar_encoder = SemanticHashEncoder(in_channels=2, hash_dim=128, backbone="cnn")
opt_encoder.eval()
sar_encoder.eval()

with torch.no_grad():
    opt_hashes = opt_encoder.encode(opt_paired)
    sar_hashes = sar_encoder.encode(sar_paired)

# Cross-modal similarity before alignment
from src.evaluation.retrieval import cross_modal_retrieval_accuracy

pre_retrieval = cross_modal_retrieval_accuracy(opt_hashes, sar_hashes)
print(f"  BEFORE alignment:")
print(f"    Optical→SAR Recall@1:  {pre_retrieval['optical_to_sar']['recall@1']:.4f}")
print(f"    Optical→SAR Recall@5:  {pre_retrieval['optical_to_sar']['recall@5']:.4f}")
print(f"    Mean cross-modal sim:  {torch.nn.functional.cosine_similarity(opt_hashes, sar_hashes, dim=-1).mean():.4f}")

print(f"\n  (In production, adversarial domain adaptation aligns these encoders)")
print(f"  (Target: Recall@1 > 0.8, cross-modal similarity > 0.92)")

# ─── Step 5: Bandwidth Analysis ─────────────────────────────────────────
print("\n[5/7] Bandwidth compression analysis...")

from src.evaluation.bandwidth_calc import compression_report, full_constellation_report

print(compression_report(hash_dim=128, data_type="sentinel2_tile"))
print(compression_report(hash_dim=128, data_type="sentinel2_patch_64"))
print(full_constellation_report(n_satellites=6, tiles_per_orbit=100))

# ─── Step 6: Constellation Simulation ───────────────────────────────────
print("\n[6/7] Running constellation consensus simulation...")

from src.constellation.simulator import ConstellationSimulator

sim = ConstellationSimulator(n_satellites=6, orbit_type="LEO", hash_dim=128)

# Simulate flood detection near Algiers
results = sim.run(
    duration_minutes=90,
    event_type="flood",
    event_location=(36.75, 3.05),  # Algiers
    event_start_minutes=10,
    consensus_threshold=3,
)

print(sim.print_report(results))

# Also simulate fire detection
fire_results = sim.run(
    duration_minutes=90,
    event_type="wildfire",
    event_location=(44.0, -120.0),  # Oregon
    event_start_minutes=5,
)
print(f"\n  Fire detection (Oregon): consensus in {fire_results['consensus_time_seconds']:.0f}s "
      f"vs traditional {fire_results['traditional_latency_seconds']:.0f}s "
      f"({fire_results['speedup_factor']:.0f}× faster)")

# ─── Step 7: Generate Visualizations ────────────────────────────────────
print("\n[7/7] Generating visualizations...")

try:
    from src.visualize import (
        plot_similarity_matrix,
        plot_hash_tsne,
        plot_compression_comparison,
    )

    plot_similarity_matrix(hashes, optical_labels, class_names)
    plot_hash_tsne(hashes, optical_labels, class_names)
    plot_compression_comparison()

    print("  All plots saved to outputs/")
except ImportError as e:
    print(f"  Skipping plots (missing dependency: {e})")
except Exception as e:
    print(f"  Plots skipped: {e}")

# ─── Summary ────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  DEMO COMPLETE")
print("=" * 70)
print(f"""
  Key Results:
  ├── Semantic Hash:    {optical_patches.shape} → {hashes.shape}
  ├── Compression:      {encoder.compression_ratio() * 100:.4f}%
  ├── Hash size:        {encoder.hash_size_bytes()} bytes (vs {12*64*64*2:,} bytes raw)
  ├── Same-class sim:   {stats['same_class_similarity_mean']:.4f}
  ├── Diff-class sim:   {stats['diff_class_similarity_mean']:.4f}
  ├── Collision rate:    {stats['collision_rate']:.6f}
  ├── Consensus time:   {results['consensus_time_seconds']:.0f}s (vs {results['traditional_latency_seconds']:.0f}s traditional)
  └── Speedup:          {results['speedup_factor']:.0f}×

  Next steps:
  1. Train the encoder:  python -m src.train --config configs/default.yaml
  2. Run predictions:    python -m src.predict --checkpoint outputs/best_model.pt
  3. Try GraphSAGE:      python -m src.train --backbone graphsage
""")
