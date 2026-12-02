"""Dataset batches and splits.

A dataset is a list of batches. Each batch is one pose-sampler seed in one
condition, and belongs wholly to one split. Splitting by batch, never by frame,
keeps poses drawn from the same random stream out of both train and test.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

SPLITS = ("train", "val", "test")
CONDITIONS = ("day", "dusk", "night", "fog", "rain")


@dataclass(frozen=True)
class Batch:
    condition: str
    seed: int
    n: int
    split: str

    @property
    def approach_id(self) -> str:
        return f"placed-{self.condition}-{self.seed:04d}"

    def frame_id(self, index: int) -> str:
        return f"{self.condition}-{self.seed:04d}-{index:05d}"


def load_batches(path: str | Path) -> list[Batch]:
    """Read and check the batch list from a splits YAML file."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    batches = [
        Batch(condition=str(b["condition"]), seed=int(b["seed"]), n=int(b["n"]), split=str(b["split"]))
        for b in raw["batches"]
    ]
    if not batches:
        raise ValueError("no batches defined")
    seeds = [b.seed for b in batches]
    if len(set(seeds)) != len(seeds):
        raise ValueError("every batch needs its own seed, or two batches would share poses")
    for b in batches:
        if b.split not in SPLITS:
            raise ValueError(f"batch seed {b.seed}: split must be one of {SPLITS}, got {b.split!r}")
        if b.condition not in CONDITIONS:
            raise ValueError(f"batch seed {b.seed}: unknown condition {b.condition!r}")
        if b.n <= 0:
            raise ValueError(f"batch seed {b.seed}: n must be positive")
    return batches


def split_by_approach(batches: list[Batch]) -> dict[str, str]:
    """approach_id -> split."""
    return {b.approach_id: b.split for b in batches}


def assign_splits(records: list, batches: list[Batch]) -> dict[str, list]:
    """Group records by split using their approach_id. Records from unknown approaches are an error."""
    lookup = split_by_approach(batches)
    out: dict[str, list] = {name: [] for name in SPLITS}
    for rec in records:
        if rec.approach_id not in lookup:
            raise KeyError(f"{rec.frame_id}: approach {rec.approach_id!r} is not in the split definition")
        out[lookup[rec.approach_id]].append(rec)
    return out
