"""Dataset records on disk.

Layout of a dataset directory (kept outside git, under data/):

    images/<frame_id>.png     the captured frame
    masks/<frame_id>.png      filled runway mask
    records/<frame_id>.json   one FrameRecord, written as soon as the frame is captured
    frames.parquet            all records, built from records/ by build_table
    manifest.json             counts, distance histogram and a hash of frames.parquet

The per-frame JSON files make a long capture resumable: a frame whose record
exists is done. The Parquet table is rebuilt from them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chakora.types import FrameRecord

ARRAY_SHAPES = {
    "pos_enu": (3,),
    "R_enu_body": (3, 3),
    "K": (3, 3),
    "R_body_cam": (3, 3),
    "cam_offset_body": (3,),
    "corners_px": (4, 2),
    "corners_visible": (4,),
}
DIST_BIN_EDGES_M = [0, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]


def record_to_row(rec: FrameRecord) -> dict:
    """Flatten a FrameRecord to JSON- and Parquet-friendly values. NaN becomes None."""
    row = {}
    for f in fields(rec):
        value = getattr(rec, f.name)
        if f.name in ARRAY_SHAPES:
            flat = np.asarray(value).ravel()
            if f.name == "corners_visible":
                value = [bool(v) for v in flat]
            else:
                value = [None if not np.isfinite(v) else float(v) for v in flat]
        elif isinstance(value, float) and not np.isfinite(value):
            value = None
        row[f.name] = value
    return row


def row_to_record(row: dict) -> FrameRecord:
    """Inverse of record_to_row."""
    kwargs = {}
    for name, value in row.items():
        if name in ARRAY_SHAPES:
            if name == "corners_visible":
                value = np.array(value, dtype=bool).reshape(ARRAY_SHAPES[name])
            else:
                value = np.array([np.nan if v is None else v for v in value], dtype=np.float64)
                value = value.reshape(ARRAY_SHAPES[name])
        elif value is None and name in ("visibility_m", "sun_elev_deg"):
            value = float("nan")
        kwargs[name] = value
    return FrameRecord(**kwargs)


def record_path(dataset_dir: Path, frame_id: str) -> Path:
    return Path(dataset_dir) / "records" / f"{frame_id}.json"


def write_record(dataset_dir: Path, rec: FrameRecord) -> Path:
    """Write one record atomically, so a crash never leaves a half-written file."""
    path = record_path(dataset_dir, rec.frame_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record_to_row(rec)), encoding="utf-8")
    tmp.replace(path)
    return path


def read_records(dataset_dir: Path) -> list[FrameRecord]:
    """All per-frame records, sorted by frame_id."""
    paths = sorted((Path(dataset_dir) / "records").glob("*.json"))
    return [row_to_record(json.loads(p.read_text(encoding="utf-8"))) for p in paths]


def build_table(dataset_dir: Path) -> Path:
    """Rebuild frames.parquet and manifest.json from records/. Returns the Parquet path."""
    dataset_dir = Path(dataset_dir)
    records = read_records(dataset_dir)
    if not records:
        raise ValueError(f"no records in {dataset_dir / 'records'}")
    rows = [record_to_row(r) for r in records]
    table = pa.Table.from_pylist(rows)
    parquet_path = dataset_dir / "frames.parquet"
    pq.write_table(table, parquet_path)

    manifest = build_manifest(records)
    manifest["parquet_sha256"] = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return parquet_path


def read_table(dataset_dir: Path) -> list[FrameRecord]:
    """Records from frames.parquet."""
    table = pq.read_table(Path(dataset_dir) / "frames.parquet")
    return [row_to_record(row) for row in table.to_pylist()]


def build_manifest(records: list[FrameRecord]) -> dict:
    """Counts by condition and capture mode, and a histogram of distance to the threshold."""
    by_condition: dict[str, int] = {}
    by_mode: dict[str, int] = {}
    for r in records:
        by_condition[r.condition] = by_condition.get(r.condition, 0) + 1
        by_mode[r.capture_mode] = by_mode.get(r.capture_mode, 0) + 1

    # Horizontal distance from the ENU origin (the threshold).
    dist = np.array([np.hypot(r.pos_enu[0], r.pos_enu[1]) for r in records])
    edges = np.array(DIST_BIN_EDGES_M, dtype=np.float64)
    counts, _ = np.histogram(dist, bins=edges)
    histogram = {f"{int(a)}-{int(b)} m": int(c) for a, b, c in zip(edges[:-1], edges[1:], counts, strict=True)}
    beyond = int(np.count_nonzero(dist >= edges[-1]))
    if beyond:
        histogram[f">= {int(edges[-1])} m"] = beyond

    return {
        "n_frames": len(records),
        "by_condition": dict(sorted(by_condition.items())),
        "by_capture_mode": dict(sorted(by_mode.items())),
        "approaches": len({r.approach_id for r in records}),
        "distance_histogram": histogram,
        "all_corners_visible": int(sum(bool(np.all(r.corners_visible)) for r in records)),
    }
