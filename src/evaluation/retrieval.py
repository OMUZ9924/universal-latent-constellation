"""
Cross-modal retrieval benchmark.

Given a set of optical hashes and SAR hashes from co-registered locations,
measure how accurately we can retrieve the correct SAR match for a given
optical query (and vice versa).

This is the key evaluation of modality invariance.
"""

import torch
import torch.nn.functional as F
from typing import Tuple


def cross_modal_retrieval_accuracy(
    optical_hashes: torch.Tensor,
    sar_hashes: torch.Tensor,
    top_k: int = 5,
) -> dict:
    """
    Cross-modal retrieval evaluation.

    Assumes optical_hashes[i] and sar_hashes[i] are co-registered
    (i.e., same location, ground truth match is index i).

    Args:
        optical_hashes: (N, D) optical hash vectors
        sar_hashes: (N, D) SAR hash vectors
        top_k: Evaluate recall@k

    Returns:
        Dictionary with retrieval metrics
    """
    N = optical_hashes.size(0)

    # Normalize
    opt_norm = F.normalize(optical_hashes, dim=-1)
    sar_norm = F.normalize(sar_hashes, dim=-1)

    # Optical → SAR retrieval
    sim_o2s = opt_norm @ sar_norm.T  # (N, N)
    ranks_o2s = _compute_ranks(sim_o2s)

    # SAR → Optical retrieval
    sim_s2o = sar_norm @ opt_norm.T
    ranks_s2o = _compute_ranks(sim_s2o)

    return {
        "optical_to_sar": {
            "recall@1": _recall_at_k(ranks_o2s, 1),
            f"recall@{top_k}": _recall_at_k(ranks_o2s, top_k),
            "median_rank": float(torch.median(ranks_o2s).item()),
            "mean_rank": float(ranks_o2s.float().mean().item()),
            "mrr": float((1.0 / ranks_o2s.float()).mean().item()),
        },
        "sar_to_optical": {
            "recall@1": _recall_at_k(ranks_s2o, 1),
            f"recall@{top_k}": _recall_at_k(ranks_s2o, top_k),
            "median_rank": float(torch.median(ranks_s2o).item()),
            "mean_rank": float(ranks_s2o.float().mean().item()),
            "mrr": float((1.0 / ranks_s2o.float()).mean().item()),
        },
    }


def _compute_ranks(sim_matrix: torch.Tensor) -> torch.Tensor:
    """Compute rank of the diagonal (correct match) for each query."""
    N = sim_matrix.size(0)
    # Sort similarities in descending order
    sorted_indices = sim_matrix.argsort(dim=1, descending=True)
    # Find where the diagonal index appears
    ground_truth = torch.arange(N, device=sim_matrix.device)
    ranks = (sorted_indices == ground_truth.unsqueeze(1)).nonzero(as_tuple=True)[1] + 1
    return ranks


def _recall_at_k(ranks: torch.Tensor, k: int) -> float:
    """Fraction of queries where correct answer is in top-k."""
    return float((ranks <= k).float().mean().item())
