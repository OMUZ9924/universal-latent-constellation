"""
Constellation Simulator — simulates zero-downlink semantic consensus
across a constellation of heterogeneous satellites.

Models:
  - LEO satellite orbits (simplified circular)
  - Onboard hash generation
  - Inter-satellite link (ISL) hash exchange
  - Consensus detection (when N satellites agree on a semantic event)
  - Comparison with traditional downlink pipeline latency
"""

import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional, List, Dict


@dataclass
class SatelliteState:
    """State of a single satellite in the simulation."""
    id: int
    name: str
    modality: str  # "optical" or "sar"
    position_deg: float  # Orbital position in degrees
    velocity_deg_per_sec: float  # Angular velocity
    hash_buffer: Optional[np.ndarray] = None  # Current semantic hash
    observed_event: bool = False
    observation_time: float = 0.0


@dataclass
class Event:
    """A ground event to be detected by the constellation."""
    event_type: str  # "flood", "fire", "earthquake", "building_change"
    latitude: float
    longitude: float
    start_time: float  # Seconds into simulation
    duration: float = 3600.0  # Default 1 hour
    intensity: float = 0.8  # 0-1, affects hash perturbation magnitude


class ConstellationSimulator:
    """
    Simulates a satellite constellation performing zero-downlink consensus.

    Each satellite:
      1. Observes a ground swath and generates a semantic hash
      2. When an event occurs, the hash changes
      3. Satellites exchange hashes via ISL
      4. Consensus is reached when multiple satellites detect the hash anomaly

    Comparison baseline: traditional pipeline where each satellite must
    wait for a ground station pass to downlink raw data.
    """

    def __init__(
        self,
        n_satellites: int = 6,
        orbit_type: str = "LEO",
        hash_dim: int = 128,
        isl_delay_ms: float = 10.0,
        ground_station_locations: Optional[List[tuple]] = None,
    ):
        self.n_satellites = n_satellites
        self.hash_dim = hash_dim
        self.isl_delay_ms = isl_delay_ms
        self.orbit_type = orbit_type

        # Orbital parameters
        if orbit_type == "LEO":
            self.altitude_km = 550
            self.orbital_period_s = 5580  # ~93 minutes
        elif orbit_type == "SSO":
            self.altitude_km = 700
            self.orbital_period_s = 5920  # ~98.7 minutes
        else:
            self.altitude_km = 550
            self.orbital_period_s = 5580

        angular_velocity = 360.0 / self.orbital_period_s

        # Create satellite constellation (evenly spaced)
        modalities = ["optical", "sar"]
        self.satellites = []
        for i in range(n_satellites):
            self.satellites.append(SatelliteState(
                id=i,
                name=f"SAT-{i:02d}",
                modality=modalities[i % len(modalities)],
                position_deg=i * (360.0 / n_satellites),
                velocity_deg_per_sec=angular_velocity,
            ))

        # Ground stations (default: a few worldwide)
        self.ground_stations = ground_station_locations or [
            (52.23, 21.01),   # Warsaw (ESA ESRIN-like)
            (28.57, -80.65),  # Cape Canaveral
            (-35.40, 148.98), # Canberra
            (78.23, 15.39),   # Svalbard
        ]

    def run(
        self,
        duration_minutes: float = 90,
        event_type: str = "flood",
        event_location: tuple = (36.75, 3.05),
        event_start_minutes: float = 10.0,
        consensus_threshold: int = 3,
        dt_seconds: float = 1.0,
    ) -> Dict:
        """
        Run the constellation simulation.

        Args:
            duration_minutes: Simulation duration
            event_type: Type of ground event
            event_location: (lat, lon) of the event
            event_start_minutes: When the event begins
            consensus_threshold: How many satellites must agree
            dt_seconds: Time step

        Returns:
            Dictionary with simulation results
        """
        duration_s = duration_minutes * 60
        event = Event(
            event_type=event_type,
            latitude=event_location[0],
            longitude=event_location[1],
            start_time=event_start_minutes * 60,
        )

        # Generate "normal" baseline hashes for each satellite
        np.random.seed(42)
        for sat in self.satellites:
            sat.hash_buffer = np.random.randn(self.hash_dim).astype(np.float32)
            sat.hash_buffer /= np.linalg.norm(sat.hash_buffer)
            sat.observed_event = False

        # Simulation loop
        consensus_time = None
        detection_times = {}
        hash_exchanges = []
        total_bytes_exchanged = 0

        t = 0.0
        while t < duration_s:
            # Update satellite positions
            for sat in self.satellites:
                sat.position_deg = (
                    sat.position_deg + sat.velocity_deg_per_sec * dt_seconds
                ) % 360

            # Check if any satellite can observe the event
            if t >= event.start_time:
                for sat in self.satellites:
                    if not sat.observed_event and self._can_observe(sat, event):
                        # Satellite detects the event — hash changes
                        event_hash = self._generate_event_hash(event, sat.modality)
                        sat.hash_buffer = event_hash
                        sat.observed_event = True
                        sat.observation_time = t
                        detection_times[sat.name] = t - event.start_time

            # Inter-satellite hash exchange
            observers = [s for s in self.satellites if s.observed_event]
            if observers:
                for sat in self.satellites:
                    if not sat.observed_event:
                        # Check if any observer can relay via ISL
                        for obs in observers:
                            if self._isl_in_range(sat, obs):
                                # Receive event hash via ISL
                                sat.hash_buffer = obs.hash_buffer.copy()
                                sat.observed_event = True
                                sat.observation_time = t + self.isl_delay_ms / 1000

                                hash_exchanges.append({
                                    "from": obs.name,
                                    "to": sat.name,
                                    "time": t,
                                    "bytes": self.hash_dim * 4,
                                })
                                total_bytes_exchanged += self.hash_dim * 4

            # Check consensus
            n_agreed = sum(1 for s in self.satellites if s.observed_event)
            if n_agreed >= consensus_threshold and consensus_time is None:
                consensus_time = t - event.start_time

            t += dt_seconds

        # Traditional pipeline baseline
        traditional_latency = self._compute_traditional_latency(event)

        n_agreed = sum(1 for s in self.satellites if s.observed_event)

        return {
            "event_type": event_type,
            "event_location": event_location,
            "n_satellites": self.n_satellites,
            "n_satellites_agree": n_agreed,
            "consensus_threshold": consensus_threshold,
            "detection_time_seconds": min(detection_times.values()) if detection_times else None,
            "consensus_time_seconds": consensus_time,
            "total_bytes_exchanged": total_bytes_exchanged,
            "n_hash_exchanges": len(hash_exchanges),
            "detection_per_satellite": detection_times,
            "traditional_latency_seconds": traditional_latency,
            "speedup_factor": (
                traditional_latency / consensus_time
                if consensus_time and consensus_time > 0
                else float("inf")
            ),
            "bandwidth_savings": {
                "traditional_bytes": self._raw_downlink_bytes(),
                "semantic_bytes": total_bytes_exchanged,
                "reduction_percent": (
                    (1 - total_bytes_exchanged / self._raw_downlink_bytes()) * 100
                    if self._raw_downlink_bytes() > 0
                    else 0
                ),
            },
        }

    def _can_observe(self, sat: SatelliteState, event: Event) -> bool:
        """Simplified: satellite can observe if orbital position is within
        field-of-view of the event location."""
        # Map event longitude to approximate orbital position
        event_orbit_pos = (event.longitude + 180) % 360
        angular_dist = abs(sat.position_deg - event_orbit_pos)
        angular_dist = min(angular_dist, 360 - angular_dist)

        # FOV ~20° swath width for LEO
        fov_half = 10.0
        return angular_dist < fov_half

    def _isl_in_range(self, sat1: SatelliteState, sat2: SatelliteState) -> bool:
        """Check if two satellites can communicate via ISL."""
        angular_dist = abs(sat1.position_deg - sat2.position_deg)
        angular_dist = min(angular_dist, 360 - angular_dist)
        # ISL range: ~120° (can communicate if not on opposite sides)
        return angular_dist < 120

    def _generate_event_hash(self, event: Event, modality: str) -> np.ndarray:
        """Generate a distinctive hash for the event.
        Different modalities produce slightly different but correlated hashes."""
        np.random.seed(hash(event.event_type) % (2**31))
        base_hash = np.random.randn(self.hash_dim).astype(np.float32)

        if modality == "sar":
            # SAR sees different features — add modality-specific perturbation
            sar_offset = np.random.randn(self.hash_dim).astype(np.float32) * 0.1
            base_hash += sar_offset

        base_hash *= event.intensity
        base_hash /= np.linalg.norm(base_hash)
        return base_hash

    def _compute_traditional_latency(self, event: Event) -> float:
        """Estimate traditional pipeline latency (downlink + processing)."""
        # Average wait for ground station pass: ~45 minutes for LEO
        ground_station_wait = 45 * 60  # seconds
        # Downlink time for raw data: ~10 minutes
        downlink_time = 10 * 60
        # Ground processing: ~15 minutes
        processing_time = 15 * 60

        return ground_station_wait + downlink_time + processing_time

    def _raw_downlink_bytes(self) -> int:
        """Total raw data that would need to be downlinked traditionally."""
        # One Sentinel-2 tile equivalent per observing satellite
        tile_bytes = 12 * 64 * 64 * 2  # Simplified: one patch
        return self.n_satellites * tile_bytes

    def print_report(self, results: Dict) -> str:
        """Pretty-print simulation results."""

        def fmt_time(seconds):
            if seconds is None:
                return "N/A"
            if seconds < 60:
                return f"{seconds:.1f}s"
            return f"{seconds / 60:.1f} min"

        report = f"""
╔══════════════════════════════════════════════════════════════╗
║         CONSTELLATION CONSENSUS SIMULATION REPORT            ║
╠══════════════════════════════════════════════════════════════╣
║  Event:    {results['event_type']:<48s}║
║  Location: {str(results['event_location']):<48s}║
║  Satellites: {results['n_satellites']:<46d}║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  ┌─ SEMANTIC HASH PIPELINE (This Work) ──────────────────┐  ║
║  │  First detection:    {fmt_time(results['detection_time_seconds']):<36s}│  ║
║  │  Consensus reached:  {fmt_time(results['consensus_time_seconds']):<36s}│  ║
║  │  Satellites agreed:  {results['n_satellites_agree']}/{results['n_satellites']:<35s}│  ║
║  │  Data transmitted:   {results['total_bytes_exchanged']:,} bytes{' ' * 25}│  ║
║  └────────────────────────────────────────────────────────┘  ║
║                                                              ║
║  ┌─ TRADITIONAL PIPELINE (Baseline) ─────────────────────┐  ║
║  │  Total latency:      {fmt_time(results['traditional_latency_seconds']):<36s}│  ║
║  │  Data to downlink:   {results['bandwidth_savings']['traditional_bytes']:,} bytes{' ' * 18}│  ║
║  └────────────────────────────────────────────────────────┘  ║
║                                                              ║
║  ⚡ Speedup:  {results['speedup_factor']:.0f}× faster{' ' * 40}║
║  📉 Bandwidth: {results['bandwidth_savings']['reduction_percent']:.2f}% reduction{' ' * 33}║
╚══════════════════════════════════════════════════════════════╝"""
        return report
