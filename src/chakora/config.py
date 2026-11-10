"""Load runway and camera configuration from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

FT_TO_M = 0.3048


@dataclass(frozen=True)
class RunwayEnd:
    ident: str
    latitude_deg: float
    longitude_deg: float
    elevation_ft: float
    heading_deg_true: float
    displaced_threshold_ft: float

    @property
    def elevation_m(self) -> float:
        return self.elevation_ft * FT_TO_M

    @property
    def displaced_threshold_m(self) -> float:
        return self.displaced_threshold_ft * FT_TO_M


@dataclass(frozen=True)
class RunwayConfig:
    airport: str
    runway: str
    length_ft: float
    width_ft: float
    surface: str
    ends: tuple[RunwayEnd, ...]
    approach_end: str
    asphalt_margin_m: float = 0.0

    @property
    def length_m(self) -> float:
        return self.length_ft * FT_TO_M

    @property
    def width_m(self) -> float:
        return self.width_ft * FT_TO_M

    @property
    def label_width_m(self) -> float:
        """Width of the visible asphalt: the nominal width plus the rendered margin on both sides."""
        return self.width_m + 2.0 * self.asphalt_margin_m

    def end(self, ident: str) -> RunwayEnd:
        for e in self.ends:
            if e.ident == ident:
                return e
        raise KeyError(f"runway end {ident!r} not in {[e.ident for e in self.ends]}")

    @property
    def landing_end(self) -> RunwayEnd:
        return self.end(self.approach_end)

    @property
    def far_end(self) -> RunwayEnd:
        others = [e for e in self.ends if e.ident != self.approach_end]
        if len(others) != 1:
            raise ValueError("expected exactly two runway ends")
        return others[0]


def load_runway(path: str | Path) -> RunwayConfig:
    """Read a runway YAML file into a RunwayConfig."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    ends = tuple(
        RunwayEnd(
            ident=str(e["ident"]),
            latitude_deg=float(e["latitude_deg"]),
            longitude_deg=float(e["longitude_deg"]),
            elevation_ft=float(e["elevation_ft"]),
            heading_deg_true=float(e["heading_deg_true"]),
            displaced_threshold_ft=float(e.get("displaced_threshold_ft", 0.0)),
        )
        for e in raw["ends"]
    )
    cfg = RunwayConfig(
        airport=str(raw["airport"]),
        runway=str(raw["runway"]),
        length_ft=float(raw["length_ft"]),
        width_ft=float(raw["width_ft"]),
        surface=str(raw.get("surface", "")),
        ends=ends,
        approach_end=str(raw["approach_end"]),
        asphalt_margin_m=float(raw.get("asphalt_margin_m", 0.0)),
    )
    _ = cfg.landing_end  # fail early if approach_end doesn't match an end
    return cfg


@dataclass(frozen=True)
class CameraConfig:
    width_px: int
    height_px: int
    hfov_deg: float
    mount_pitch_deg: float
    mount_yaw_deg: float
    mount_offset_body_m: tuple[float, float, float]

    @property
    def offset_body(self) -> np.ndarray:
        """Camera position from the aircraft reference point, body axes, metres."""
        return np.array(self.mount_offset_body_m, dtype=np.float64)


def load_camera(path: str | Path) -> CameraConfig:
    """Read a camera YAML file into a CameraConfig."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    mount = raw.get("mount", {})
    offset = tuple(float(v) for v in mount.get("offset_body_m", (0.0, 0.0, 0.0)))
    if len(offset) != 3:
        raise ValueError(f"mount.offset_body_m needs 3 values, got {len(offset)}")

    cfg = CameraConfig(
        width_px=int(raw["width_px"]),
        height_px=int(raw["height_px"]),
        hfov_deg=float(raw["hfov_deg"]),
        mount_pitch_deg=float(mount.get("pitch_deg", 0.0)),
        mount_yaw_deg=float(mount.get("yaw_deg", 0.0)),
        mount_offset_body_m=offset,
    )
    if cfg.width_px <= 0 or cfg.height_px <= 0:
        raise ValueError("image size must be positive")
    if not 0.0 < cfg.hfov_deg < 180.0:
        raise ValueError(f"hfov_deg must be in (0, 180), got {cfg.hfov_deg}")
    return cfg
