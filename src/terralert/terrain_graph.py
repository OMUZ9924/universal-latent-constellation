"""
Terrain Graph Constructor for TERRALERT.

Builds a PyTorch Geometric spatial graph from geospatial data sources:
  - Digital Elevation Model (DEM) — loaded via Rasterio (chunked, memory-safe)
  - Building footprints          — loaded via GeoPandas (vector polygons)

Graph structure:
  - Nodes : geographic grid cells (superpixels) over the area of interest
  - Edges : spatial proximity within a configurable radius (k-NN via
            scipy.spatial.cKDTree for O(N log N) construction)
  - Node features : [elevation_norm, building_density, eirp_influence,
                     x_norm, y_norm]  — shape (N, 5)

Design decisions:
  - Sparse cKDTree radius query avoids O(N²) brute-force edge construction.
  - Rasterio chunked reading avoids loading full DEM tiles into RAM.
  - GeoPandas spatial clip crops building footprints to the area of interest.
  - ``from_synthetic`` provides a full synthetic dataset for CI/testing.
"""

import numpy as np
import torch
from torch_geometric.data import Data
from typing import List, Optional, Tuple


class TerrainGraphBuilder:
    """
    Constructs a spatial graph from terrain and urban-morphology data.

    Supports two data paths:
      1. Real geospatial files: ``from_dem`` + ``from_buildings`` → ``build_graph``
      2. Fully synthetic terrain: ``from_synthetic`` (no files required)

    Args:
        grid_resolution: Number of grid cells per axis (total nodes = N²).
        radius_m:        Maximum edge length in metres (spatial proximity).
        freq_mhz:        Carrier frequency — used by downstream RF models.
    """

    def __init__(
        self,
        grid_resolution: int = 50,
        radius_m: float = 1000.0,
        freq_mhz: float = 800.0,
    ):
        self.grid_resolution = grid_resolution
        self.radius_m = radius_m
        self.freq_mhz = freq_mhz

    # ------------------------------------------------------------------
    # Public: synthetic data path (no external files required)
    # ------------------------------------------------------------------

    def from_synthetic(
        self,
        area_extent: Tuple[float, float, float, float] = (0.0, 0.0, 10_000.0, 10_000.0),
        antenna_positions: Optional[List[Tuple[float, float, float]]] = None,
        seed: int = 42,
    ) -> Data:
        """
        Generate a synthetic terrain graph for testing and demonstration.

        Terrain is a superposition of Gaussian hills.  Building density is a
        spatially-correlated random field produced by Gaussian smoothing.
        EIRP influence is the inverse-distance-weighted sum of antenna powers.

        Args:
            area_extent:       (x_min, y_min, x_max, y_max) in metres.
            antenna_positions: List of (x_m, y_m, eirp_dbm) tuples.
                               Defaults to two centrally-placed antennas.
            seed:              NumPy random seed for reproducibility.

        Returns:
            PyTorch Geometric ``Data`` object ready for GNN inference.
        """
        rng = np.random.default_rng(seed)
        xmin, ymin, xmax, ymax = area_extent
        g = self.grid_resolution

        xs = np.linspace(xmin, xmax, g)
        ys = np.linspace(ymin, ymax, g)
        xx, yy = np.meshgrid(xs, ys)  # (g, g)

        # ── Synthetic DEM: superposition of Gaussian hills ──────────────
        elevation = np.zeros((g, g), dtype=np.float32)
        n_hills = int(rng.integers(3, 8))
        for _ in range(n_hills):
            cx = rng.uniform(xmin, xmax)
            cy = rng.uniform(ymin, ymax)
            height = rng.uniform(50.0, 300.0)
            sigma = rng.uniform(500.0, 2_000.0)
            sigma_sq = sigma ** 2
            elevation += height * np.exp(
                -((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma_sq)
            ).astype(np.float32)

        # ── Building density: Gaussian-smoothed random field ────────────
        from scipy.ndimage import gaussian_filter

        raw = rng.random((g, g)).astype(np.float32)
        building_density = np.clip(
            gaussian_filter(raw, sigma=3.0).astype(np.float32) * 1.5, 0.0, 1.0
        )

        # ── EIRP influence field ─────────────────────────────────────────
        if antenna_positions is None:
            dx = xmax - xmin
            dy = ymax - ymin
            antenna_positions = [
                (xmin + dx / 3.0, ymin + dy / 2.0, 46.0),
                (xmin + 2.0 * dx / 3.0, ymin + dy / 2.0, 46.0),
            ]

        eirp_field = np.zeros((g, g), dtype=np.float32)
        for ax, ay, eirp in antenna_positions:
            dist = np.sqrt((xx - ax) ** 2 + (yy - ay) ** 2).astype(np.float32)
            eirp_field += eirp / (1.0 + dist / 1_000.0)

        return self._build_graph(
            elevation=elevation,
            building_density=building_density,
            eirp_field=eirp_field,
            xx=xx,
            yy=yy,
            xmin=xmin,
            ymin=ymin,
            xmax=xmax,
            ymax=ymax,
        )

    # ------------------------------------------------------------------
    # Public: real geospatial data paths
    # ------------------------------------------------------------------

    def from_dem(
        self,
        dem_path: str,
        bounds: Optional[Tuple[float, float, float, float]] = None,
        chunk_size: int = 512,
    ) -> Tuple[np.ndarray, dict]:
        """
        Load a DEM from a GeoTIFF using Rasterio with chunked (tiled) reading.

        Memory efficiency: the raster is read in ``chunk_size × chunk_size``
        windows so that multi-GB national DEMs never fully occupy RAM.

        Args:
            dem_path:   Path to GeoTIFF Digital Elevation Model.
            bounds:     Optional (left, bottom, right, top) crop window in
                        the raster's native CRS.
            chunk_size: Tile size for chunked reading (pixels).

        Returns:
            ``(elevation_array, meta)`` where *meta* contains CRS,
            transform, and nodata value.

        Raises:
            ImportError: if ``rasterio`` is not installed.
        """
        try:
            import rasterio
            import rasterio.windows as rwin
        except ImportError as exc:
            raise ImportError(
                "rasterio is required for DEM loading. "
                "Install with: pip install 'rasterio>=1.3.11'"
            ) from exc

        with rasterio.open(dem_path) as src:
            meta = {
                "crs": src.crs,
                "transform": src.transform,
                "nodata": src.nodata,
            }

            if bounds is not None:
                window = rwin.from_bounds(*bounds, transform=src.transform)
                row_off = int(window.row_off)
                col_off = int(window.col_off)
                full_h = int(window.height)
                full_w = int(window.width)
            else:
                row_off, col_off = 0, 0
                full_h, full_w = src.height, src.width

            # Pre-allocate output array — avoids repeated reallocation
            elevation = np.empty((full_h, full_w), dtype=np.float32)

            for r in range(0, full_h, chunk_size):
                for c in range(0, full_w, chunk_size):
                    rh = min(chunk_size, full_h - r)
                    cw = min(chunk_size, full_w - c)
                    tile_window = rasterio.windows.Window(
                        col_off + c, row_off + r, cw, rh
                    )
                    chunk = src.read(1, window=tile_window).astype(np.float32)
                    if src.nodata is not None:
                        chunk[chunk == src.nodata] = 0.0
                    elevation[r : r + rh, c : c + cw] = chunk

        return elevation, meta

    def from_buildings(
        self,
        buildings_path: str,
        bounds: Optional[Tuple[float, float, float, float]] = None,
        resolution_m: float = 100.0,
    ) -> np.ndarray:
        """
        Rasterise building footprints into a building-density grid.

        Each output cell contains the fraction of its area covered by
        building polygons — the primary "spatial friction" measure for
        urban RF attenuation in the TERRALERT model.

        Args:
            buildings_path: Path to GeoJSON / GeoPackage / Shapefile.
            bounds:         Optional (xmin, ymin, xmax, ymax) crop box
                            in the same CRS as the file.
            resolution_m:   Output raster cell size (metres).

        Returns:
            2-D ``float32`` building-density array ∈ [0, 1].

        Raises:
            ImportError: if ``geopandas`` is not installed.
        """
        try:
            import geopandas as gpd
        except ImportError as exc:
            raise ImportError(
                "geopandas is required for building footprint loading. "
                "Install with: pip install 'geopandas>=1.1.2'"
            ) from exc

        gdf = gpd.read_file(buildings_path, bbox=bounds)
        if gdf.empty:
            return np.zeros((1, 1), dtype=np.float32)

        if bounds is not None:
            xmin, ymin, xmax, ymax = bounds
        else:
            xmin, ymin, xmax, ymax = gdf.total_bounds

        nx = max(1, int((xmax - xmin) / resolution_m))
        ny = max(1, int((ymax - ymin) / resolution_m))
        density = np.zeros((ny, nx), dtype=np.float32)

        cell_area_m2 = resolution_m ** 2
        # Iterate over buildings once (O(B) outer, O(1) per building)
        for geom in gdf.geometry:
            if geom is None or geom.is_empty:
                continue
            bx1, by1, bx2, by2 = geom.bounds
            c0 = max(0, int((bx1 - xmin) / resolution_m))
            c1 = min(nx, int(np.ceil((bx2 - xmin) / resolution_m)))
            r0 = max(0, int((by1 - ymin) / resolution_m))
            r1 = min(ny, int(np.ceil((by2 - ymin) / resolution_m)))
            if c0 >= c1 or r0 >= r1:
                continue
            # Distribute footprint area across covered cells
            covered_cells = (c1 - c0) * (r1 - r0)
            contribution = min(geom.area / max(covered_cells * cell_area_m2, 1e-9), 1.0)
            density[r0:r1, c0:c1] = np.minimum(
                density[r0:r1, c0:c1] + contribution, 1.0
            )

        return np.clip(density, 0.0, 1.0)

    def build_graph(
        self,
        elevation: np.ndarray,
        building_density: np.ndarray,
        antenna_positions: Optional[List[Tuple[float, float, float]]] = None,
        area_extent: Tuple[float, float, float, float] = (0.0, 0.0, 10_000.0, 10_000.0),
    ) -> Data:
        """
        Build a PyG graph from pre-loaded elevation and building arrays.

        Use this after calling ``from_dem`` and ``from_buildings``.

        Args:
            elevation:         (H, W) DEM array (m a.s.l.).
            building_density:  (H, W) building density ∈ [0, 1].
            antenna_positions: List of (x_m, y_m, eirp_dbm) tuples.
            area_extent:       (x_min, y_min, x_max, y_max) in metres.

        Returns:
            PyTorch Geometric ``Data`` object.
        """
        xmin, ymin, xmax, ymax = area_extent
        g = self.grid_resolution

        xs = np.linspace(xmin, xmax, g)
        ys = np.linspace(ymin, ymax, g)
        xx, yy = np.meshgrid(xs, ys)

        # Resize inputs to grid_resolution
        from scipy.ndimage import zoom

        def _resize(arr: np.ndarray) -> np.ndarray:
            if arr.shape == (g, g):
                return arr.astype(np.float32)
            return zoom(arr.astype(np.float32), (g / arr.shape[0], g / arr.shape[1]))

        elevation_r = _resize(elevation)
        building_r = np.clip(_resize(building_density), 0.0, 1.0)

        if antenna_positions is None:
            dx = xmax - xmin
            dy = ymax - ymin
            antenna_positions = [
                (xmin + dx / 3.0, ymin + dy / 2.0, 46.0),
                (xmin + 2.0 * dx / 3.0, ymin + dy / 2.0, 46.0),
            ]

        eirp_field = np.zeros((g, g), dtype=np.float32)
        for ax, ay, eirp in antenna_positions:
            dist = np.sqrt((xx - ax) ** 2 + (yy - ay) ** 2).astype(np.float32)
            eirp_field += eirp / (1.0 + dist / 1_000.0)

        return self._build_graph(
            elevation=elevation_r,
            building_density=building_r,
            eirp_field=eirp_field,
            xx=xx,
            yy=yy,
            xmin=xmin,
            ymin=ymin,
            xmax=xmax,
            ymax=ymax,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_graph(
        self,
        elevation: np.ndarray,
        building_density: np.ndarray,
        eirp_field: np.ndarray,
        xx: np.ndarray,
        yy: np.ndarray,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
    ) -> Data:
        """
        Construct a PyG Data object from rasterised terrain fields.

        Node features (5 dimensions):
            0: elevation_norm   ∈ [0, 1]
            1: building_density ∈ [0, 1]
            2: eirp_influence   ∈ [0, 1]  (normalised inverse-distance EIRP)
            3: x_norm           ∈ [0, 1]  (geographic x coordinate)
            4: y_norm           ∈ [0, 1]  (geographic y coordinate)

        Edges: spatial proximity within ``self.radius_m`` (directed, both ways).
        """
        # Flatten all grids to 1-D node arrays
        elev_flat = elevation.flatten()
        bd_flat = building_density.flatten()
        eirp_flat = eirp_field.flatten()
        x_flat = xx.flatten().astype(np.float32)
        y_flat = yy.flatten().astype(np.float32)

        # Min-max normalise continuous features
        def _norm(arr: np.ndarray) -> np.ndarray:
            lo, hi = arr.min(), arr.max()
            return (arr - lo) / max(hi - lo, 1e-8)

        x_norm = (x_flat - xmin) / max(xmax - xmin, 1.0)
        y_norm = (y_flat - ymin) / max(ymax - ymin, 1.0)

        node_features = np.stack(
            [_norm(elev_flat), bd_flat, _norm(eirp_flat), x_norm, y_norm], axis=1
        ).astype(np.float32)

        # Sparse spatial edges via cKDTree (O(N log N))
        edge_index = self._radius_edges(x_flat, y_flat)

        pos = torch.from_numpy(
            np.stack([x_flat, y_flat], axis=1).astype(np.float32)
        )

        data = Data(
            x=torch.from_numpy(node_features),
            edge_index=torch.from_numpy(edge_index),
            pos=pos,
        )
        data.elevation = torch.from_numpy(elev_flat.astype(np.float32))
        data.building_density = torch.from_numpy(bd_flat.astype(np.float32))
        data.eirp_field = torch.from_numpy(eirp_flat.astype(np.float32))
        data.grid_size = self.grid_resolution

        return data

    def _radius_edges(
        self, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """
        Build a directed edge list for all node pairs within ``radius_m``.

        Uses ``scipy.spatial.cKDTree.query_pairs`` for O(N log N) complexity
        instead of O(N²) brute-force — critical for large grids.

        Returns:
            (2, E) int64 edge index array.
        """
        from scipy.spatial import cKDTree

        coords = np.stack([x, y], axis=1)
        tree = cKDTree(coords)
        pairs = tree.query_pairs(self.radius_m, output_type="ndarray")

        if pairs.shape[0] == 0:
            return np.zeros((2, 0), dtype=np.int64)

        # Make directed: forward + backward
        edges = np.vstack([pairs, pairs[:, ::-1]])  # (2*E, 2)
        return edges.T.astype(np.int64)  # (2, 2*E)
