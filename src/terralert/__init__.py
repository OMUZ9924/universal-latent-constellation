"""
TERRALERT — Territorial Simulator for FR-Alert Coverage Analysis.

Models RF signal propagation across French territories, accounting for:
  - Spillover Effect: alerts reaching unintended adjacent zones
  - Spatial Masking: topography and urban density blocking signals

Core components:
  - TerritoryGraph: builds a spatial graph of communes/territories
  - RFPropagationModel: physics-based RF signal attenuation
  - TerritorySTGNN: Spatio-Temporal GNN for coverage prediction
  - TERRALERTSimulator: end-to-end simulation with comparison baseline
"""

from .territory_graph import TerritoryGraph, TerritoryNode
from .rf_propagation import RFPropagationModel, PropagationEffect
from .st_gnn import TerritorySTGNN
from .simulator import TERRALERTSimulator
from .metrics import TerralertMetrics, print_metrics_table

__all__ = [
    "TerritoryGraph",
    "TerritoryNode",
    "RFPropagationModel",
    "PropagationEffect",
    "TerritorySTGNN",
    "TERRALERTSimulator",
    "TerralertMetrics",
    "print_metrics_table",
]
