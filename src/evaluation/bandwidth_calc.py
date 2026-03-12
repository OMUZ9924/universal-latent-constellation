"""
Bandwidth compression calculator.

Computes and reports the compression ratio between raw satellite data
and semantic hash vectors — the core "99.9% bandwidth reduction" claim.
"""

from typing import Optional


# Typical raw data sizes
RAW_SIZES = {
    "sentinel2_tile": {
        "description": "Full Sentinel-2 L2A tile (109.8km × 109.8km, 13 bands)",
        "size_bytes": 13 * 10980 * 10980 * 2,  # 13 bands × 10980² × 16-bit
    },
    "sentinel2_patch_64": {
        "description": "Sentinel-2 64×64 patch (12 bands, 16-bit)",
        "size_bytes": 12 * 64 * 64 * 2,
    },
    "sentinel2_patch_256": {
        "description": "Sentinel-2 256×256 patch (12 bands, 16-bit)",
        "size_bytes": 12 * 256 * 256 * 2,
    },
    "sentinel1_tile": {
        "description": "Sentinel-1 GRD tile (250km swath, VV+VH)",
        "size_bytes": 2 * 25000 * 16000 * 2,  # Approximate
    },
    "sentinel1_patch_64": {
        "description": "Sentinel-1 64×64 patch (2 polarizations, 16-bit)",
        "size_bytes": 2 * 64 * 64 * 2,
    },
}


def hash_size(hash_dim: int = 128, dtype_bytes: int = 4) -> int:
    """Size of a single semantic hash in bytes."""
    return hash_dim * dtype_bytes


def compression_ratio(
    original_size_bytes: int,
    hash_dim: int = 128,
    dtype_bytes: int = 4,
) -> float:
    """
    Compute compression ratio.

    Returns: float between 0 and 1 (e.g., 0.9999 = 99.99% reduction)
    """
    h_size = hash_size(hash_dim, dtype_bytes)
    return 1.0 - (h_size / original_size_bytes)


def compression_report(
    original_size_bytes: Optional[int] = None,
    hash_dim: int = 128,
    dtype_bytes: int = 4,
    data_type: str = "sentinel2_tile",
) -> str:
    """
    Generate a human-readable compression report.

    Args:
        original_size_bytes: Raw data size. If None, uses data_type preset.
        hash_dim: Hash dimensionality
        dtype_bytes: Bytes per hash element (4 for float32, 2 for float16)
        data_type: Key from RAW_SIZES dict

    Returns:
        Formatted report string
    """
    if original_size_bytes is None:
        if data_type not in RAW_SIZES:
            raise ValueError(f"Unknown data_type: {data_type}. Options: {list(RAW_SIZES.keys())}")
        info = RAW_SIZES[data_type]
        original_size_bytes = info["size_bytes"]
        description = info["description"]
    else:
        description = "Custom input"

    h_size = hash_size(hash_dim, dtype_bytes)
    ratio = compression_ratio(original_size_bytes, hash_dim, dtype_bytes)

    def fmt_bytes(b: int) -> str:
        for unit, threshold in [("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)]:
            if b >= threshold:
                return f"{b / threshold:.2f} {unit}"
        return f"{b} bytes"

    report = f"""
╔══════════════════════════════════════════════════════════════╗
║            BANDWIDTH COMPRESSION REPORT                      ║
╠══════════════════════════════════════════════════════════════╣
║  Input:  {description:<50s}║
║  Raw size:           {fmt_bytes(original_size_bytes):<38s}║
║  Hash dimensions:    {hash_dim:<38d}║
║  Hash dtype:         float{dtype_bytes * 8:<34d}║
║  Hash size:          {fmt_bytes(h_size):<38s}║
║                                                              ║
║  ┌────────────────────────────────────────────────────────┐  ║
║  │  COMPRESSION RATIO:  {ratio * 100:.6f}%{' ' * 30}│  ║
║  │  SIZE REDUCTION:     {original_size_bytes / h_size:,.0f}×{' ' * 34}│  ║
║  └────────────────────────────────────────────────────────┘  ║
╚══════════════════════════════════════════════════════════════╝"""

    return report


def full_constellation_report(
    n_satellites: int = 6,
    tiles_per_orbit: int = 100,
    hash_dim: int = 128,
    orbit_period_minutes: int = 90,
) -> str:
    """Report bandwidth savings for an entire constellation per orbit."""
    tile_size = RAW_SIZES["sentinel2_tile"]["size_bytes"]
    h_size = hash_size(hash_dim)

    total_raw = n_satellites * tiles_per_orbit * tile_size
    total_hash = n_satellites * tiles_per_orbit * h_size

    def fmt_bytes(b):
        for unit, threshold in [("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)]:
            if b >= threshold:
                return f"{b / threshold:.2f} {unit}"
        return f"{b} bytes"

    return f"""
Constellation Report ({n_satellites} satellites, {orbit_period_minutes}-min orbit)
{'='*60}
Tiles captured per orbit:     {tiles_per_orbit} per satellite
Total raw data per orbit:     {fmt_bytes(total_raw)}
Total hash data per orbit:    {fmt_bytes(total_hash)}
Bandwidth saved per orbit:    {fmt_bytes(total_raw - total_hash)}
Compression ratio:            {compression_ratio(tile_size, hash_dim) * 100:.4f}%

Daily savings (16 orbits):    {fmt_bytes((total_raw - total_hash) * 16)}
"""
