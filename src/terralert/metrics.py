"""
TERRALERT Metrics — evaluation functions and formatted metrics table.

Provides:
  - TerralertMetrics: dataclass holding all scalar evaluation metrics
  - compute_metrics(): derive metrics from a simulator run result
  - print_metrics_table(): ASCII/Unicode table for terminal or screen-share
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class TerralertMetrics:
    """All scalar metrics for one TERRALERT simulation run."""

    # Coverage
    baseline_coverage: float     # Fraction of target communes alerted
    gnn_coverage: float          # Same, using st-GNN

    # Spillover (false alarms)
    baseline_spillover: float    # Fraction of non-target communes alerted
    gnn_spillover: float

    # Spatial masking (missed alerts)
    baseline_mask: float         # Fraction of target communes missed
    gnn_mask: float

    # Derived
    coverage_improvement: float  # gnn_coverage - baseline_coverage
    spillover_reduction: float   # baseline_spillover - gnn_spillover
    mask_reduction: float        # baseline_mask - gnn_mask

    # Context
    n_target_communes: int
    n_total_communes: int
    target_zone: Optional[int]


def compute_metrics(run_result: Dict) -> TerralertMetrics:
    """Extract a TerralertMetrics object from a TERRALERTSimulator.run() result."""
    b = run_result["baseline"]
    g = run_result["gnn"]
    imp = run_result["improvement"]

    return TerralertMetrics(
        baseline_coverage=b["coverage_rate"],
        gnn_coverage=g["coverage_rate"],
        baseline_spillover=b["spillover_rate"],
        gnn_spillover=g["spillover_rate"],
        baseline_mask=b["mask_rate"],
        gnn_mask=g["mask_rate"],
        coverage_improvement=imp["coverage_gain"],
        spillover_reduction=imp["spillover_reduction"],
        mask_reduction=imp["mask_reduction"],
        n_target_communes=run_result["n_target_communes"],
        n_total_communes=run_result["n_total_communes"],
        target_zone=run_result["target_zone"],
    )


def print_metrics_table(metrics_list: list, scenario_names: list) -> str:
    """
    Render a comparison metrics table across multiple scenarios.

    Parameters
    ----------
    metrics_list : list of TerralertMetrics
    scenario_names : list of str (same length)

    Returns
    -------
    Formatted string table.
    """
    header_cols = [
        "Scenario",
        "Coverage\nBaseline",
        "Coverage\nst-GNN",
        "Coverage\nΔ",
        "Spillover\nBaseline",
        "Spillover\nst-GNN",
        "Spillover\nΔ",
        "Mask\nBaseline",
        "Mask\nst-GNN",
        "Mask\nΔ",
    ]

    # Column widths
    col_w = [20, 12, 12, 10, 12, 12, 10, 12, 12, 10]
    sep = "─"
    corner_tl, corner_tr = "╔", "╗"
    corner_bl, corner_br = "╚", "╝"
    mid_l, mid_r = "╠", "╣"
    vert = "║"
    horiz = "═"

    def pad(s: str, w: int, align: str = "center") -> str:
        s = str(s)
        if len(s) > w:
            s = s[: w - 1] + "…"
        if align == "left":
            return s.ljust(w)
        if align == "right":
            return s.rjust(w)
        return s.center(w)

    def hline(left: str, right: str, fill: str = horiz) -> str:
        parts = [fill * (w + 2) for w in col_w]
        return left + "╦".join(parts) + right

    def data_hline() -> str:
        parts = [horiz * (w + 2) for w in col_w]
        return mid_l + "╬".join(parts) + mid_r

    def row(*cells) -> str:
        parts = []
        for cell, w in zip(cells, col_w):
            parts.append(f" {pad(cell, w)} ")
        return vert + vert.join(parts) + vert

    lines = []
    lines.append(hline(corner_tl, corner_tr))

    # Title
    total_width = sum(col_w) + 3 * len(col_w) - 1
    title = " TERRALERT — FR-Alert Coverage Metrics (Baseline vs st-GNN) "
    lines.append(vert + title.center(total_width + 2) + vert)
    lines.append(data_hline())

    # Header (single line per col, shorten names)
    short_headers = [
        "Scenario",
        "Cov. Base",
        "Cov. GNN",
        "Cov. Δ",
        "Spill. Base",
        "Spill. GNN",
        "Spill. Δ",
        "Mask Base",
        "Mask GNN",
        "Mask Δ",
    ]
    lines.append(row(*short_headers))
    lines.append(data_hline())

    # Data rows
    for name, m in zip(scenario_names, metrics_list):
        def pct(v: float) -> str:
            return f"{v * 100:+.1f}%"

        lines.append(row(
            name,
            f"{m.baseline_coverage * 100:.1f}%",
            f"{m.gnn_coverage * 100:.1f}%",
            pct(m.coverage_improvement),
            f"{m.baseline_spillover * 100:.1f}%",
            f"{m.gnn_spillover * 100:.1f}%",
            pct(-m.spillover_reduction),   # sign: reduction = improvement
            f"{m.baseline_mask * 100:.1f}%",
            f"{m.gnn_mask * 100:.1f}%",
            pct(-m.mask_reduction),
        ))

    lines.append(hline(corner_bl, corner_br))
    return "\n".join(lines)


def print_rf_summary_table(rf_summary: Dict) -> str:
    """
    Render a small table summarising RF propagation model results.
    """
    lines = [
        "╔══════════════════════════════════════════════════════╗",
        "║        RF Propagation Model — Summary                ║",
        "╠══════════════════════════════════════════════════════╣",
        f"║  Total graph edges:          {rf_summary['n_edges']:<23d}║",
        f"║  Mean path loss:             {rf_summary['mean_path_loss_db']:>7.1f} dB{'':>14s}║",
        f"║  Mean received power:        {rf_summary['mean_received_dbm']:>7.1f} dBm{'':>13s}║",
        f"║  % edges above threshold:    {rf_summary['pct_above_threshold']:>6.1f}%{'':>15s}║",
        "╠══════════════════════════════════════════════════════╣",
        f"║  Mean spillover probability: {rf_summary['mean_spillover_prob']:>7.3f}{'':>16s}║",
        f"║  Mean mask probability:      {rf_summary['mean_mask_prob']:>7.3f}{'':>16s}║",
        f"║  High-spillover edges:       {rf_summary['high_spillover_edges']:<23d}║",
        f"║  High-mask edges:            {rf_summary['high_mask_edges']:<23d}║",
        "╚══════════════════════════════════════════════════════╝",
    ]
    return "\n".join(lines)
