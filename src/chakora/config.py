"""Load runway configuration from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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

    @property
    def length_m(self) -> float:
        return self.length_ft * FT_TO_M

    @property
    def width_m(self) -> float:
        return self.width_ft * FT_TO_M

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
    )
    cfg.landing_end  # fail early if approach_end doesn't match an end
    return cfg
