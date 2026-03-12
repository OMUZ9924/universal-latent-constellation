"""
Visualization tools for semantic hash analysis.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
from typing import Optional, List


def plot_similarity_matrix(
    hashes: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    class_names: Optional[List[str]] = None,
    save_path: str = "outputs/similarity_matrix.png",
    title: str = "Pairwise Cosine Similarity",
):
    """Plot heatmap of pairwise hash similarities."""
    from .evaluation.hash_quality import compute_similarity_matrix

    sim = compute_similarity_matrix(hashes).cpu().numpy()

    # Sort by label for cleaner visualization
    if labels is not None:
        sort_idx = labels.argsort()
        sim = sim[sort_idx][:, sort_idx]
        labels = labels[sort_idx]

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Cosine Similarity")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Patch Index")
    ax.set_ylabel("Patch Index")

    # Add class boundaries
    if labels is not None:
        unique_labels = labels.unique()
        for l in unique_labels:
            boundary = (labels == l).nonzero(as_tuple=True)[0][-1].item() + 0.5
            ax.axhline(boundary, color="black", linewidth=0.5)
            ax.axvline(boundary, color="black", linewidth=0.5)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_hash_tsne(
    hashes: torch.Tensor,
    labels: torch.Tensor,
    class_names: Optional[List[str]] = None,
    save_path: str = "outputs/hash_tsne.png",
    title: str = "Semantic Hash Space (t-SNE)",
):
    """2D t-SNE visualization of hash vectors."""
    from sklearn.manifold import TSNE

    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    embeddings_2d = tsne.fit_transform(hashes.cpu().numpy())

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    unique_labels = labels.unique()
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = labels == label
        name = class_names[label] if class_names else f"Class {label}"
        ax.scatter(
            embeddings_2d[mask, 0],
            embeddings_2d[mask, 1],
            c=[colors[i]],
            label=name,
            alpha=0.7,
            s=50,
        )

    ax.legend(fontsize=11)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.3)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_cross_modal_alignment(
    optical_hashes: torch.Tensor,
    sar_hashes: torch.Tensor,
    labels: torch.Tensor,
    class_names: Optional[List[str]] = None,
    save_path: str = "outputs/cross_modal_alignment.png",
):
    """Visualize how well optical and SAR hashes align in 2D."""
    from sklearn.manifold import TSNE

    all_hashes = torch.cat([optical_hashes, sar_hashes]).cpu().numpy()
    n = optical_hashes.size(0)

    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    embeddings_2d = tsne.fit_transform(all_hashes)

    opt_2d = embeddings_2d[:n]
    sar_2d = embeddings_2d[n:]

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Draw lines connecting co-registered pairs
    for i in range(n):
        ax.plot(
            [opt_2d[i, 0], sar_2d[i, 0]],
            [opt_2d[i, 1], sar_2d[i, 1]],
            "gray",
            alpha=0.2,
            linewidth=0.5,
        )

    # Plot optical points
    ax.scatter(opt_2d[:, 0], opt_2d[:, 1], c="blue", marker="o",
               label="Optical", alpha=0.7, s=40)
    # Plot SAR points
    ax.scatter(sar_2d[:, 0], sar_2d[:, 1], c="red", marker="^",
               label="SAR", alpha=0.7, s=40)

    ax.legend(fontsize=12)
    ax.set_title("Cross-Modal Hash Alignment (t-SNE)", fontsize=14)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.3)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_compression_comparison(
    save_path: str = "outputs/compression_comparison.png",
):
    """Bar chart comparing raw data size vs semantic hash size."""
    from .evaluation.bandwidth_calc import RAW_SIZES, hash_size

    categories = ["Sentinel-2\nTile", "S2 Patch\n256×256", "S2 Patch\n64×64", "S1 Patch\n64×64"]
    keys = ["sentinel2_tile", "sentinel2_patch_256", "sentinel2_patch_64", "sentinel1_patch_64"]

    raw_sizes = [RAW_SIZES[k]["size_bytes"] for k in keys]
    hash_sizes = [hash_size(128)] * len(keys)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Linear scale
    x = np.arange(len(categories))
    width = 0.35
    ax1.bar(x - width / 2, raw_sizes, width, label="Raw Data", color="#e74c3c")
    ax1.bar(x + width / 2, hash_sizes, width, label="Semantic Hash", color="#2ecc71")
    ax1.set_ylabel("Size (bytes)")
    ax1.set_title("Data Size Comparison (Linear)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.legend()

    # Log scale
    ax2.bar(x - width / 2, raw_sizes, width, label="Raw Data", color="#e74c3c")
    ax2.bar(x + width / 2, hash_sizes, width, label="Semantic Hash", color="#2ecc71")
    ax2.set_ylabel("Size (bytes, log scale)")
    ax2.set_title("Data Size Comparison (Log Scale)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.legend()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")
