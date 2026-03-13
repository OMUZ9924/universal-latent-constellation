"""
RF Propagation Model — physics-inspired signal propagation for FR-Alert.

Models two core phenomena identified in the TERRALERT project:

  1. **Spillover Effect**: An alert intended for zone A leaks into adjacent
     zone B because the emitting base station's coverage radius crosses
     the administrative boundary.  Modelled as a function of:
       - Distance from the boundary
       - Terrain openness (low elevation std → flat → more spillover)
       - Number of shared base stations

  2. **Spatial Masking**: Zone B should receive the alert but doesn't,
     because the terrain (high ridge, dense urban canyon) attenuates
     the RF signal below the detection threshold.  Modelled via a
     simplified Okumura-Hata / COST-231 path-loss formula augmented
     with a terrain-roughness factor.

Both effects are computed per directed edge in the territory graph.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from .territory_graph import TerritoryGraph, TerritoryNode


@dataclass
class PropagationEffect:
    """Describes the RF propagation characteristics of one directed edge."""

    src: int          # Source node id
    dst: int          # Destination node id
    distance_km: float

    # Core signal metrics
    path_loss_db: float           # Total path loss (dB)
    received_power_dbm: float     # Received power at destination

    # Derived classifications
    spillover_probability: float  # Prob. of unintended alert reaching dst
    mask_probability: float       # Prob. that intended alert is blocked

    # Contributing factors (for explainability / visualisation)
    terrain_attenuation_db: float
    urban_attenuation_db: float
    free_space_loss_db: float


# Physical constants
TRANSMIT_POWER_DBM = 46.0     # Typical 4G base-station Tx power
ANTENNA_GAIN_DB = 15.0        # Directional antenna gain
NOISE_FLOOR_DBM = -110.0      # Receiver sensitivity threshold
FREQUENCY_MHZ = 800.0         # FR-Alert uses 4G 800 MHz band (low-band)
ALERT_THRESHOLD_DBM = -95.0   # Minimum power for reliable alert delivery

# Pre-computed Friis free-space offset:  20*log10(4π/c) where c in m/s and freq in MHz
# = 20*log10(4*π*(1e6/3e8)) ≈ -147.55 dB
_FRIIS_CONST_DB = float(20 * np.log10(4 * np.pi / 3e8 * 1e6))


def _free_space_loss(distance_km: float, frequency_mhz: float) -> float:
    """Friis free-space path loss in dB."""
    if distance_km <= 0:
        return 0.0
    distance_m = distance_km * 1000
    loss = 20 * np.log10(distance_m) + 20 * np.log10(frequency_mhz) + _FRIIS_CONST_DB
    return float(loss)


def _terrain_attenuation(elevation_mean: float, elevation_std: float) -> float:
    """
    Extra attenuation due to terrain roughness (dB).

    Flat lowlands (<100 m, low std): near-zero extra loss.
    Mountainous terrain: up to ~20 dB extra.
    Model: linear in (elevation_mean/500) + 2*(elevation_std/200), capped at 20 dB.
    """
    rough = (elevation_mean / 500.0) + 2.0 * (elevation_std / 200.0)
    return float(np.clip(rough * 5.0, 0.0, 20.0))


def _urban_attenuation(urban_index: float) -> float:
    """
    Extra attenuation due to urban clutter / building shadowing (dB).

    COST-231 Walfisch-Ikegami model simplified:
    Dense urban (index=1): ~15 dB additional loss.
    Rural (index=0): 0 dB.
    """
    return float(urban_index * 15.0)


class RFPropagationModel:
    """
    Computes per-edge RF propagation effects for all edges in a territory graph.

    Usage
    -----
    model = RFPropagationModel(graph)
    effects = model.compute()            # list of PropagationEffect
    spillover, mask = model.edge_probs() # (E,) tensors for the GNN
    """

    def __init__(
        self,
        graph: TerritoryGraph,
        frequency_mhz: float = FREQUENCY_MHZ,
        tx_power_dbm: float = TRANSMIT_POWER_DBM,
        threshold_dbm: float = ALERT_THRESHOLD_DBM,
    ):
        self.graph = graph
        self.frequency_mhz = frequency_mhz
        self.tx_power_dbm = tx_power_dbm
        self.threshold_dbm = threshold_dbm

        self._effects: List[PropagationEffect] = []
        self._computed = False

    def compute(self) -> List[PropagationEffect]:
        """Compute propagation effects for all edges. Results are cached."""
        if self._computed:
            return self._effects

        pos = self.graph.positions()
        nodes = self.graph.nodes
        ei = self.graph.edge_index  # (2, E)

        self._effects = []
        for k in range(ei.shape[1]):
            src_id = int(ei[0, k])
            dst_id = int(ei[1, k])
            src: TerritoryNode = nodes[src_id]
            dst: TerritoryNode = nodes[dst_id]

            # Haversine-approximate distance (degrees → km, ~111 km/°)
            dlat = (dst.lat - src.lat) * 111.0
            dlon = (dst.lon - src.lon) * 111.0 * np.cos(np.radians((src.lat + dst.lat) / 2))
            dist_km = float(np.sqrt(dlat ** 2 + dlon ** 2))
            dist_km = max(dist_km, 0.1)

            fsl = _free_space_loss(dist_km, self.frequency_mhz)
            t_att = _terrain_attenuation(
                (src.elevation_mean + dst.elevation_mean) / 2,
                (src.elevation_std + dst.elevation_std) / 2,
            )
            u_att = _urban_attenuation((src.urban_index + dst.urban_index) / 2)

            total_loss = fsl + t_att + u_att
            received = self.tx_power_dbm + ANTENNA_GAIN_DB - total_loss

            # Spillover probability: high when src has many BS (large coverage area),
            # terrain is flat, and distance is within the cell's broadcast radius.
            # Using a larger base range (15 km) to reflect real Cell Broadcast coverage
            # areas where adjacent-department spillover is a known issue.
            spillover_range_km = 15.0 + src.n_base_stations * 0.8
            p_spill = float(np.clip(
                np.exp(-dist_km / spillover_range_km) * (1.0 - t_att / 20.0),
                0.0, 1.0,
            ))

            # Mask probability: high when signal is below threshold
            margin_db = received - self.threshold_dbm
            # Sigmoid-like: P(mask) → 0 when margin is large, → 1 when below threshold
            p_mask = float(1.0 / (1.0 + np.exp(margin_db * 0.3)))

            self._effects.append(PropagationEffect(
                src=src_id,
                dst=dst_id,
                distance_km=dist_km,
                path_loss_db=total_loss,
                received_power_dbm=received,
                spillover_probability=p_spill,
                mask_probability=p_mask,
                terrain_attenuation_db=t_att,
                urban_attenuation_db=u_att,
                free_space_loss_db=fsl,
            ))

        self._computed = True
        return self._effects

    def edge_probs(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (spillover_probs, mask_probs) as (E,) float arrays.
        Triggers compute() if not yet done.
        """
        effects = self.compute()
        spillover = np.array([e.spillover_probability for e in effects], dtype=np.float32)
        mask = np.array([e.mask_probability for e in effects], dtype=np.float32)
        return spillover, mask

    def summary(self) -> dict:
        """Aggregate summary statistics over all edges."""
        effects = self.compute()
        spillover = np.array([e.spillover_probability for e in effects])
        mask = np.array([e.mask_probability for e in effects])
        received = np.array([e.received_power_dbm for e in effects])

        high_spillover_edges = int((spillover > 0.5).sum())
        high_mask_edges = int((mask > 0.5).sum())

        return {
            "n_edges": len(effects),
            "mean_path_loss_db": float(np.mean([e.path_loss_db for e in effects])),
            "mean_received_dbm": float(np.mean(received)),
            "mean_spillover_prob": float(spillover.mean()),
            "mean_mask_prob": float(mask.mean()),
            "high_spillover_edges": high_spillover_edges,
            "high_mask_edges": high_mask_edges,
            "pct_above_threshold": float((received > ALERT_THRESHOLD_DBM).mean() * 100),
        }
