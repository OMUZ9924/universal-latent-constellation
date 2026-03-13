"""
RF Propagation Models for FR-Alert (Cell Broadcast) Coverage Simulation.

Implements physics-based path loss models that account for:
  - Free-space attenuation (Friis equation)
  - Terrain diffraction (knife-edge / Fresnel-Kirchhoff)
  - Urban building clutter (spatial friction)
  - Log-normal shadowing (stochastic coverage probability)

These physics features feed into the spatio-temporal GNN as
physics-informed node/edge attributes, fusing telecommunications
physics with spatial machine learning.

References:
  - Okumura (1968), Hata (1980): empirical urban path loss
  - ITU-R P.526-15: knife-edge diffraction
  - 3GPP TR 38.901: 5G channel model
"""

import numpy as np
from typing import Optional, Union

# Speed of light (m/s)
_C = 3e8

ArrayLike = Union[float, np.ndarray]


# ---------------------------------------------------------------------------
# Free-space path loss
# ---------------------------------------------------------------------------


def free_space_path_loss(distance_m: ArrayLike, freq_mhz: float) -> ArrayLike:
    """
    Free-space path loss (Friis transmission equation).

    FSPL(dB) = 20·log10(d) + 20·log10(f) + 20·log10(4π/c)
             = 20·log10(d) + 20·log10(f_Hz) − 147.55

    Args:
        distance_m: Distance in metres (scalar or numpy array).
        freq_mhz:   Carrier frequency in MHz.

    Returns:
        Path loss in dB (positive = attenuation).
    """
    d = np.maximum(np.asarray(distance_m, dtype=float), 1.0)
    freq_hz = freq_mhz * 1e6
    return 20.0 * np.log10(d) + 20.0 * np.log10(freq_hz) - 147.55


# ---------------------------------------------------------------------------
# Hata-Okumura empirical model
# ---------------------------------------------------------------------------


def hata_urban_path_loss(
    distance_m: ArrayLike,
    freq_mhz: float = 800.0,
    h_base_m: float = 30.0,
    h_mobile_m: float = 1.5,
    environment: str = "urban",
) -> ArrayLike:
    """
    Hata-Okumura empirical path loss model (150–1500 MHz range).

    Widely used for macro-cell 4G/5G link budgets in emergency systems.
    The model captures the effect of urban morphology on path loss
    without explicit ray-tracing.

    Args:
        distance_m:   Distance in metres (scalar or array).
        freq_mhz:     Carrier frequency in MHz (150–1500).
        h_base_m:     Base-station antenna height above ground (m).
        h_mobile_m:   Mobile / CPE antenna height above ground (m).
        environment:  ``"urban"`` | ``"suburban"`` | ``"rural"``.

    Returns:
        Path loss in dB.
    """
    d_km = np.maximum(np.asarray(distance_m, dtype=float), 1.0) / 1000.0
    f = float(freq_mhz)

    # Mobile-antenna height correction factor
    if environment == "urban" and f >= 300.0:
        a_h = 3.2 * (np.log10(11.75 * h_mobile_m)) ** 2 - 4.97
    else:
        a_h = (1.1 * np.log10(f) - 0.7) * h_mobile_m - (1.56 * np.log10(f) - 0.8)

    # Okumura-Hata urban median path loss
    lu = (
        69.55
        + 26.16 * np.log10(f)
        - 13.82 * np.log10(h_base_m)
        - a_h
        + (44.9 - 6.55 * np.log10(h_base_m)) * np.log10(d_km)
    )

    if environment == "suburban":
        lu -= 2.0 * (np.log10(f / 28.0)) ** 2 + 5.4
    elif environment == "rural":
        # L50(rural) = L50(urban) − 4.78·[log10(f)]² + 18.33·log10(f) − 40.94
        lu -= 4.78 * (np.log10(f)) ** 2 - 18.33 * np.log10(f) + 40.94

    return lu


# ---------------------------------------------------------------------------
# Knife-edge diffraction (terrain masking)
# ---------------------------------------------------------------------------


def knife_edge_diffraction_loss(
    profile_heights: np.ndarray,
    distances_m: np.ndarray,
    tx_height_m: float,
    rx_height_m: float,
    freq_mhz: float = 800.0,
) -> float:
    """
    Single knife-edge diffraction loss for terrain obstacles (ITU-R P.526).

    Computes the Fresnel-Kirchhoff diffraction parameter ν for the highest
    terrain obstacle along the TX–RX path and converts it to additional
    path loss. This is the primary "Spatial Masking" (trous dans la raquette)
    mechanism in hilly terrain.

    Args:
        profile_heights: (N,) elevation profile in metres a.s.l. from TX to RX.
        distances_m:     (N,) cumulative distances from TX in metres.
        tx_height_m:     TX antenna height above sea level (m).
        rx_height_m:     RX height above sea level (m).
        freq_mhz:        Carrier frequency in MHz.

    Returns:
        Diffraction loss in dB (≥ 0).
    """
    if len(profile_heights) < 3:
        return 0.0

    d_total = distances_m[-1]
    if d_total <= 0.0:
        return 0.0

    wavelength = _C / (freq_mhz * 1e6)

    # Line-of-sight height at each terrain sample point
    los_heights = (
        tx_height_m + (rx_height_m - tx_height_m) * distances_m / d_total
    )

    # Excess height above LOS (positive ↔ obstacle blocks signal)
    h_excess = profile_heights - los_heights

    d_tx = np.maximum(distances_m, 1.0)
    d_rx = np.maximum(d_total - distances_m, 1.0)

    # Fresnel-Kirchhoff parameter ν for each point along profile
    nu = h_excess * np.sqrt(2.0 * d_total / (wavelength * d_tx * d_rx))
    nu_max = float(nu.max())

    # Empirical approximation: ratio = |E_d / E_0| (Rappaport, 2001)
    # Diffraction LOSS (dB) = −20·log10(ratio); positive when obstacle blocks signal.
    if nu_max <= -0.7:
        return 0.0
    elif nu_max <= 0.0:
        ratio = 0.5 - 0.62 * nu_max
    elif nu_max <= 1.0:
        ratio = 0.5 * np.exp(-0.95 * nu_max)
    elif nu_max <= 2.4:
        inner = 0.1184 - (0.38 - 0.1 * nu_max) ** 2
        ratio = 0.4 - np.sqrt(max(float(inner), 0.0))
    else:
        ratio = 0.225 / nu_max

    ratio = max(float(ratio), 1e-10)
    return max(0.0, float(-20.0 * np.log10(ratio)))


# ---------------------------------------------------------------------------
# Building / urban-clutter attenuation
# ---------------------------------------------------------------------------


def building_attenuation(
    building_density: ArrayLike,
    material_factor_db: float = 15.0,
) -> ArrayLike:
    """
    Urban morphology clutter attenuation ("spatial friction").

    Models the additional loss introduced by dense concrete buildings —
    the primary cause of "spillover effects" (Effets de bord) near
    administrative borders in FR-Alert deployments.

    Args:
        building_density:   Fraction of area covered by buildings ∈ [0, 1].
        material_factor_db: Max attenuation for fully-dense urban block (dB).
                            Typical: 5 dB wood, 15 dB concrete, 25 dB reinforced.

    Returns:
        Attenuation in dB.
    """
    bd = np.clip(np.asarray(building_density, dtype=float), 0.0, 1.0)
    return bd * material_factor_db


# ---------------------------------------------------------------------------
# Combined received-power estimator
# ---------------------------------------------------------------------------


def compute_received_power_dbm(
    eirp_dbm: float,
    distance_m: ArrayLike,
    elevation_profile: Optional[np.ndarray] = None,
    distance_profile: Optional[np.ndarray] = None,
    building_density: ArrayLike = 0.0,
    freq_mhz: float = 800.0,
    environment: str = "urban",
    tx_height_m: float = 30.0,
    rx_height_m: float = 1.5,
) -> ArrayLike:
    """
    Compute received signal power at each location.

    Total loss = Hata path loss + terrain diffraction + building attenuation.
    This is the physics baseline used by the TERRALERT GNN as a reference.

    Args:
        eirp_dbm:          Equivalent Isotropic Radiated Power (dBm).
        distance_m:        Distance from antenna (m), scalar or array.
        elevation_profile: Optional terrain height profile (m a.s.l.).
        distance_profile:  Corresponding cumulative distances (m).
        building_density:  Fraction of area covered by buildings [0, 1].
        freq_mhz:          Carrier frequency in MHz.
        environment:       ``"urban"`` | ``"suburban"`` | ``"rural"``.
        tx_height_m:       Transmitter antenna height (m).
        rx_height_m:       Receiver height (m).

    Returns:
        Received power in dBm (scalar or array matching ``distance_m``).
    """
    path_loss = hata_urban_path_loss(
        distance_m, freq_mhz, tx_height_m, rx_height_m, environment
    )

    diff_loss = 0.0
    if elevation_profile is not None and distance_profile is not None:
        diff_loss = knife_edge_diffraction_loss(
            elevation_profile, distance_profile, tx_height_m, rx_height_m, freq_mhz
        )

    build_atten = building_attenuation(building_density)

    return eirp_dbm - path_loss - float(diff_loss) - build_atten


# ---------------------------------------------------------------------------
# Log-normal coverage probability
# ---------------------------------------------------------------------------


def coverage_probability(
    received_power_dbm: ArrayLike,
    threshold_dbm: float = -90.0,
    shadowing_std_db: float = 8.0,
) -> ArrayLike:
    """
    Probability that received power exceeds the Cell Broadcast threshold.

    Uses the log-normal shadowing model: actual received power is
    modelled as a Gaussian random variable (in dB) centred on the
    deterministic path-loss prediction.

    P(coverage) = Φ((P_rx − P_thr) / σ)

    Args:
        received_power_dbm: Mean received power (dBm), scalar or array.
        threshold_dbm:      Minimum power for FR-Alert reception (dBm).
                            Typical 4G/5G Cell Broadcast: −90 to −100 dBm.
        shadowing_std_db:   Log-normal shadowing σ (dB).
                            Typical: 8 dB outdoor, 12 dB indoor.

    Returns:
        Coverage probability ∈ [0, 1].
    """
    from scipy.special import erfc

    x = (np.asarray(received_power_dbm, dtype=float) - threshold_dbm) / (
        shadowing_std_db * np.sqrt(2.0)
    )
    # erfc(-x)/2 = Φ(x)
    return 0.5 * erfc(-x)
