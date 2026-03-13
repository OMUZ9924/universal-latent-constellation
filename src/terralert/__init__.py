"""
TERRALERT — FR-Alert Territorial Simulator.

Public API exports:
  - ``FRAlertSimulator`` : main simulation orchestrator
  - ``Antenna``          : eNodeB / Cell Broadcast antenna
  - ``AlertZone``        : target geographic alert zone
  - ``SimulationResult`` : per-method output metrics
  - ``TERRALERTModel``   : spatio-temporal GNN for coverage prediction
  - ``TerrainGraphBuilder``: geospatial graph constructor (DEM + buildings)
  - rf_propagation utilities: ``free_space_path_loss``,
    ``hata_urban_path_loss``, ``knife_edge_diffraction_loss``,
    ``building_attenuation``, ``compute_received_power_dbm``,
    ``coverage_probability``
"""

from .alert_simulator import FRAlertSimulator, Antenna, AlertZone, SimulationResult
from .st_gnn import TERRALERTModel, SpatialRFEncoder
from .terrain_graph import TerrainGraphBuilder
from .rf_propagation import (
    free_space_path_loss,
    hata_urban_path_loss,
    knife_edge_diffraction_loss,
    building_attenuation,
    compute_received_power_dbm,
    coverage_probability,
)

__all__ = [
    # Simulator
    "FRAlertSimulator",
    "Antenna",
    "AlertZone",
    "SimulationResult",
    # GNN
    "TERRALERTModel",
    "SpatialRFEncoder",
    # Graph builder
    "TerrainGraphBuilder",
    # RF physics
    "free_space_path_loss",
    "hata_urban_path_loss",
    "knife_edge_diffraction_loss",
    "building_attenuation",
    "compute_received_power_dbm",
    "coverage_probability",
]
