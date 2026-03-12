"""
Hash quality metrics — evaluate semantic hash vectors.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional


def cosine_similarity(h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
    """
    Compute cosine similarity between two hash vectors or batches.

    Args:
        h1, h2: Hash vectors of shape (D,) or (B, D)

    Returns:
        Scalar or (B,) cosine similarities
    """
    if h1.dim() == 1:
        h1 = h1.unsqueeze(0)
    if h2.dim() == 1:
        h2 = h2.unsqueeze(0)
    return F.cosine_similarity(h1, h2, dim=-1)


def compute_similarity_matrix(hashes: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise cosine similarity matrix.

    Args:
        hashes: (N, D) hash vectors

    Returns:
        (N, N) similarity matrix
    """
    hashes_norm = F.normalize(hashes, dim=-1)
    return hashes_norm @ hashes_norm.T


def hash_collision_rate(
    hashes: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.95,
) -> dict:
    """
    Measure hash collision rate — how often different-class patches
    produce overly similar hashes (false collisions).

    Args:
        hashes: (N, D) hash vectors
        labels: (N,) class labels
        threshold: Similarity above which two hashes are considered "colliding"

    Returns:
        Dictionary with collision statistics
    """
    sim_matrix = compute_similarity_matrix(hashes)
    N = hashes.size(0)

    # Create masks
    same_class = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff_class = ~same_class
    upper_tri = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)

    # Same-class similarity (should be high)
    same_mask = same_class & upper_tri
    same_sims = sim_matrix[same_mask] if same_mask.any() else torch.tensor([0.0])

    # Different-class similarity (should be low)
    diff_mask = diff_class & upper_tri
    diff_sims = sim_matrix[diff_mask] if diff_mask.any() else torch.tensor([0.0])

    # Collisions: different class but high similarity
    n_collisions = (diff_sims > threshold).sum().item()
    n_diff_pairs = diff_mask.sum().item()

    return {
        "same_class_similarity_mean": same_sims.mean().item(),
        "same_class_similarity_std": same_sims.std().item(),
        "diff_class_similarity_mean": diff_sims.mean().item(),
        "diff_class_similarity_std": diff_sims.std().item(),
        "collision_rate": n_collisions / max(n_diff_pairs, 1),
        "n_collisions": n_collisions,
        "n_diff_pairs": n_diff_pairs,
        "threshold": threshold,
    }


def hash_entropy(hashes: torch.Tensor, n_bins: int = 50) -> float:
    """
    Estimate the entropy of the hash distribution.

    Higher entropy = better utilization of the hash space.
    """
    # Compute per-dimension histograms and average entropy
    entropies = []
    for d in range(hashes.size(1)):
        values = hashes[:, d].cpu().numpy()
        hist, _ = np.histogram(values, bins=n_bins, density=True)
        hist = hist[hist > 0]
        bin_width = (values.max() - values.min()) / n_bins
        probs = hist * bin_width
        probs = probs / probs.sum()
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        entropies.append(entropy)

    return float(np.mean(entropies))


def discriminability_score(
    hashes: torch.Tensor, labels: torch.Tensor
) -> float:
    """
    Score how well hashes separate different classes.

    Returns: (mean_same - mean_diff) / (std_same + std_diff + eps)
    Higher = better separation.
    """
    stats = hash_collision_rate(hashes, labels)
    numerator = stats["same_class_similarity_mean"] - stats["diff_class_similarity_mean"]
    denominator = stats["same_class_similarity_std"] + stats["diff_class_similarity_std"] + 1e-8
    return numerator / denominator
