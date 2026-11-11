"""Pose sampler for placed-pose capture (BUILD_PLAN Phase 1).

Draws aircraft poses in an approach corridor: distance stratified so far frames
are not under-represented, lateral offset growing with distance, a band around
the glide path, and attitude offsets. Everything is seeded; the same seed and
count give the same poses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from chakora.pose.guidance import ApproachGeometry

UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class CorridorConfig:
    dist_min_m: float = 200.0
    dist_max_m: float = 8000.0
    n_dist_bins: int = 16  # equal-width strata, filled evenly
    lateral_near_m: float = 30.0  # largest lateral offset at dist_min_m
    lateral_far_m: float = 150.0  # largest lateral offset at dist_max_m
    glide_path_deg: float = 3.0
    glide_dev_deg: float = 1.5  # band around the glide path, each side
    min_height_m: float = 3.0
    roll_deg: float = 10.0
    crab_deg: float = 10.0
    pitch_min_deg: float = -4.0  # approach attitude range
    pitch_max_deg: float = 2.0

    def __post_init__(self) -> None:
        if not 0.0 < self.dist_min_m < self.dist_max_m:
            raise ValueError("need 0 < dist_min_m < dist_max_m")
        if self.n_dist_bins < 1:
            raise ValueError("n_dist_bins must be at least 1")
        if self.glide_dev_deg >= self.glide_path_deg:
            raise ValueError("glide_dev_deg must be smaller than glide_path_deg")

    def lateral_max_m(self, dist_m: float) -> float:
        """Largest lateral offset allowed at a distance: wider far out."""
        frac = (dist_m - self.dist_min_m) / (self.dist_max_m - self.dist_min_m)
        return self.lateral_near_m + frac * (self.lateral_far_m - self.lateral_near_m)


@dataclass(frozen=True)
class PoseSample:
    """One sampled pose, relative to the runway."""

    dist_m: float  # before the threshold, along the runway axis
    lateral_m: float  # positive right of the centreline, as seen on final
    height_m: float  # above the threshold
    roll_deg: float  # positive right wing down
    pitch_deg: float  # positive nose up
    crab_deg: float  # heading minus runway heading, positive nose right

    def as_dict(self) -> dict:
        return asdict(self)


def sample_poses(n: int, seed: int, cfg: CorridorConfig | None = None) -> list[PoseSample]:
    """n poses in the corridor, stratified by distance, in a seeded random order."""
    cfg = cfg or CorridorConfig()
    rng = np.random.default_rng(seed)

    # Stratify: sample i goes in bin i mod n_bins, uniformly within the bin.
    edges = np.linspace(cfg.dist_min_m, cfg.dist_max_m, cfg.n_dist_bins + 1)
    bins = np.arange(n) % cfg.n_dist_bins
    dist = edges[bins] + rng.uniform(0.0, 1.0, n) * (edges[bins + 1] - edges[bins])

    lateral_unit = rng.uniform(-1.0, 1.0, n)
    glide = cfg.glide_path_deg + rng.uniform(-cfg.glide_dev_deg, cfg.glide_dev_deg, n)
    roll = rng.uniform(-cfg.roll_deg, cfg.roll_deg, n)
    pitch = rng.uniform(cfg.pitch_min_deg, cfg.pitch_max_deg, n)
    crab = rng.uniform(-cfg.crab_deg, cfg.crab_deg, n)

    samples = []
    for i in rng.permutation(n):  # shuffle so a partial capture still covers every distance
        d = float(dist[i])
        height = max(cfg.min_height_m, d * np.tan(np.radians(glide[i])))
        samples.append(PoseSample(
            dist_m=d,
            lateral_m=float(lateral_unit[i] * cfg.lateral_max_m(d)),
            height_m=float(height),
            roll_deg=float(roll[i]),
            pitch_deg=float(pitch[i]),
            crab_deg=float(crab[i]),
        ))
    return samples


def sample_to_pose(sample: PoseSample, geom: ApproachGeometry) -> tuple[np.ndarray, float, float, float]:
    """Aircraft state for a sample: (pos_enu, roll_deg, pitch_deg, heading_deg_true)."""
    pos = (geom.threshold_enu - sample.dist_m * geom.axis_enu
           + sample.lateral_m * geom.right_enu + sample.height_m * UP)
    runway_heading = np.degrees(np.arctan2(geom.axis_enu[0], geom.axis_enu[1]))
    heading = float((runway_heading + sample.crab_deg) % 360.0)
    return pos, sample.roll_deg, sample.pitch_deg, heading
