"""
Territory Graph — builds a spatial graph of communes/territories for
the TERRALERT simulation.

In production, this would ingest real GeoPandas GeoDataFrames and
Rasterio DEMs. Here we generate fully synthetic but realistic data
that mirrors the structure of such inputs, so the pipeline can run
without those optional heavy dependencies.

Each node in the graph represents one administrative commune, with:
  - 2-D centroid (lat/lon)
  - Population density (inhabitants / km²)
  - Terrain elevation statistics (mean, std from synthetic DEM)
  - Urban density index (0 = rural, 1 = dense urban)
  - Number of active 4G/5G base stations in the zone

Edges connect geographically adjacent communes (Voronoi / k-NN).
"""

import numpy as np
import torch
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class TerritoryNode:
    """Attributes of a single territorial unit (commune)."""

    id: int
    name: str
    lat: float
    lon: float
    population_density: float   # inhabitants / km²
    elevation_mean: float       # metres above sea level
    elevation_std: float        # terrain roughness proxy
    urban_index: float          # 0 (rural) → 1 (dense urban)
    n_base_stations: int        # 4G/5G cells covering this zone
    department: int             # French department number (1-95)

    # Derived at simulation time
    alert_received: bool = False
    alert_time: Optional[float] = None
    spillover_victim: bool = False   # received alert not intended for it
    masked: bool = False             # should have received but didn't


class TerritoryGraph:
    """
    Builds and holds a spatial graph of French-like territories.

    Parameters
    ----------
    n_communes : int
        Number of territorial nodes (communes) to generate.
    n_departments : int
        Number of higher-level aggregation zones (departments).
    seed : int
        Random seed for reproducibility.
    k_neighbors : int
        k-NN connectivity for the adjacency graph.
    """

    # Reduced bounding box simulating a single French multi-department region
    # (Rhône-Alpes / Auvergne corridor: alpine + peri-urban mix)
    # Using a tighter area so commune distances are realistic for Cell Broadcast
    # spillover (typically 5-20 km at department boundaries).
    LAT_MIN, LAT_MAX = 44.0, 47.0
    LON_MIN, LON_MAX = 2.0, 7.5

    def __init__(
        self,
        n_communes: int = 100,
        n_departments: int = 10,
        seed: int = 42,
        k_neighbors: int = 6,
    ):
        self.n_communes = n_communes
        self.n_departments = n_departments
        self.k_neighbors = k_neighbors
        self.seed = seed

        self.nodes: List[TerritoryNode] = []
        self.edge_index: np.ndarray = np.zeros((2, 0), dtype=np.int64)
        self.edge_distances: np.ndarray = np.array([])

        self._build()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def node_feature_matrix(self) -> torch.Tensor:
        """
        Return node features as a (N, F) float tensor.

        Features per node (F = 6):
          [pop_density_norm, elev_mean_norm, elev_std_norm,
           urban_index, n_bs_norm, dept_norm]
        """
        rows = []
        for n in self.nodes:
            rows.append([
                n.population_density / 5000.0,    # normalise
                n.elevation_mean / 2000.0,
                n.elevation_std / 500.0,
                n.urban_index,
                n.n_base_stations / 20.0,
                n.department / self.n_departments,
            ])
        return torch.tensor(rows, dtype=torch.float32)

    def edge_index_tensor(self) -> torch.Tensor:
        """Return edge index as (2, E) long tensor."""
        return torch.tensor(self.edge_index, dtype=torch.long)

    def edge_attr_tensor(self) -> torch.Tensor:
        """Return edge attributes (normalised distance) as (E, 1) tensor."""
        d_norm = self.edge_distances / (self.edge_distances.max() + 1e-8)
        return torch.tensor(d_norm, dtype=torch.float32).unsqueeze(1)

    def positions(self) -> np.ndarray:
        """Return (N, 2) array of (lat, lon) positions."""
        return np.array([[n.lat, n.lon] for n in self.nodes])

    def reset_alerts(self) -> None:
        """Reset alert state on every node (for a new simulation run)."""
        for n in self.nodes:
            n.alert_received = False
            n.alert_time = None
            n.spillover_victim = False
            n.masked = False

    # ------------------------------------------------------------------
    # Internal construction helpers
    # ------------------------------------------------------------------

    def _build(self) -> None:
        """Generate synthetic communes and build the adjacency graph."""
        rng = np.random.default_rng(self.seed)

        # Department centres: spread across France to create diverse terrain
        dept_centres_lat = rng.uniform(self.LAT_MIN + 1, self.LAT_MAX - 1, self.n_departments)
        dept_centres_lon = rng.uniform(self.LON_MIN + 1, self.LON_MAX - 1, self.n_departments)

        # Mark some departments as "mountain" and some as "urban" for realism
        n_mountain_depts = max(1, self.n_departments // 3)
        mountain_depts = set(range(n_mountain_depts))
        urban_depts = set(range(self.n_departments - n_mountain_depts, self.n_departments))

        dept_assignment = rng.integers(0, self.n_departments, self.n_communes)

        for i in range(self.n_communes):
            dept = int(dept_assignment[i])
            # Scatter around department centre
            lat = float(np.clip(
                dept_centres_lat[dept] + rng.normal(0, 0.4),
                self.LAT_MIN, self.LAT_MAX,
            ))
            lon = float(np.clip(
                dept_centres_lon[dept] + rng.normal(0, 0.6),
                self.LON_MIN, self.LON_MAX,
            ))

            # Terrain varies by department type
            if dept in mountain_depts:
                # Alpine / mountainous departments
                elevation_mean = float(np.clip(
                    rng.uniform(400, 1800) + rng.exponential(100),
                    100, 2500,
                ))
                elevation_std = float(np.clip(
                    elevation_mean * rng.uniform(0.20, 0.50),
                    50, 700,
                ))
                urban_index = float(np.clip(rng.beta(0.3, 4.0), 0.0, 0.6))
                n_base_stations = max(1, int(rng.poisson(3) + urban_index * 5))
            elif dept in urban_depts:
                # Urban / peri-urban departments
                elevation_mean = float(np.clip(rng.exponential(80), 0, 400))
                elevation_std = float(np.clip(rng.exponential(30), 0, 150))
                urban_index = float(np.clip(rng.beta(3.0, 1.5), 0.3, 1.0))
                n_base_stations = max(3, int(urban_index * 20 + rng.poisson(4)))
            else:
                # Mixed / rural departments
                elevation_mean = float(np.clip(
                    rng.uniform(50, 600) + rng.exponential(80),
                    0, 1000,
                ))
                elevation_std = float(np.clip(
                    elevation_mean * rng.uniform(0.08, 0.30),
                    0, 300,
                ))
                urban_index = float(np.clip(rng.beta(0.8, 2.0), 0.0, 1.0))
                n_base_stations = max(1, int(urban_index * 12 + rng.poisson(3)))

            pop_density = float(np.clip(
                urban_index * 4000 + rng.exponential(200),
                1, 20000,
            ))

            self.nodes.append(TerritoryNode(
                id=i,
                name=f"Commune-{i:03d}",
                lat=lat,
                lon=lon,
                population_density=pop_density,
                elevation_mean=elevation_mean,
                elevation_std=elevation_std,
                urban_index=urban_index,
                n_base_stations=n_base_stations,
                department=dept + 1,
            ))

        self._build_knn_edges(rng)

    def _build_knn_edges(self, rng: np.random.Generator) -> None:
        """Build k-NN adjacency from spatial positions."""
        pos = self.positions()
        edges = []
        dists = []

        for i in range(self.n_communes):
            # Euclidean distance (approximate; fine for ~France scale)
            d = np.linalg.norm(pos - pos[i], axis=1)
            d[i] = np.inf
            neighbours = np.argsort(d)[: self.k_neighbors]
            for j in neighbours:
                edges.append([i, int(j)])
                edges.append([int(j), i])
                dists.append(d[j])
                dists.append(d[j])

        # Deduplicate
        seen = set()
        unique_edges = []
        unique_dists = []
        for e, d in zip(edges, dists):
            key = (min(e[0], e[1]), max(e[0], e[1]))
            if key not in seen:
                seen.add(key)
                unique_edges.append([e[0], e[1]])
                unique_edges.append([e[1], e[0]])
                unique_dists.append(d)
                unique_dists.append(d)

        self.edge_index = np.array(unique_edges, dtype=np.int64).T
        self.edge_distances = np.array(unique_dists, dtype=np.float32)
