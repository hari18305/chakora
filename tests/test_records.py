import json

import numpy as np
import pytest

from chakora.dataset.records import (
    build_manifest,
    build_table,
    read_records,
    read_table,
    record_path,
    record_to_row,
    row_to_record,
    write_record,
)
from chakora.types import FrameRecord


def make_record(frame_id="day-0001-00000", condition="day", pos=(10.0, -2000.0, 105.0), **overrides):
    kwargs = dict(
        frame_id=frame_id, approach_id="placed-0001", capture_mode="placed", t_sim=12.5,
        image_path=f"images/{frame_id}.png",
        lat=8.5, lon=76.9, alt_msl=117.0, roll=2.0, pitch=-1.0, heading_true=135.8,
        pos_enu=np.array(pos), R_enu_body=np.eye(3),
        K=np.array([[2058.6, 0.0, 960.0], [0.0, 2058.6, 540.0], [0.0, 0.0, 1.0]]),
        R_body_cam=np.eye(3), cam_offset_body=np.zeros(3),
        corners_px=np.array([[940.0, 540.0], [980.0, 540.0], [968.0, 486.0], [952.0, 486.0]]),
        corners_visible=np.array([True, True, True, True]),
        mask_path=f"masks/{frame_id}.png", condition=condition, visibility_m=20000.0, sun_elev_deg=60.0,
    )
    kwargs.update(overrides)
    return FrameRecord(**kwargs)


def assert_same(a: FrameRecord, b: FrameRecord):
    for name in a.__dataclass_fields__:
        x, y = getattr(a, name), getattr(b, name)
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y)
        elif isinstance(x, float) and np.isnan(x):
            assert np.isnan(y)
        else:
            assert x == y, name


def test_row_round_trip_keeps_every_field():
    rec = make_record()
    assert_same(row_to_record(record_to_row(rec)), rec)


def test_row_is_plain_json():
    row = record_to_row(make_record())
    assert json.loads(json.dumps(row)) == row
    assert row["corners_visible"] == [True, True, True, True]
    assert len(row["R_enu_body"]) == 9


def test_nan_corners_and_missing_values_survive():
    corners = np.array([[np.nan, np.nan], [np.nan, np.nan], [968.0, 486.0], [952.0, 486.0]])
    rec = make_record(corners_px=corners, corners_visible=np.array([False, False, True, True]),
                      visibility_m=float("nan"), mask_path=None)
    back = row_to_record(json.loads(json.dumps(record_to_row(rec))))
    assert_same(back, rec)


def test_write_and_read_records(tmp_path):
    for i in range(3):
        write_record(tmp_path, make_record(frame_id=f"day-0001-{i:05d}"))
    assert record_path(tmp_path, "day-0001-00001").exists()
    assert not list((tmp_path / "records").glob("*.tmp"))
    records = read_records(tmp_path)
    assert [r.frame_id for r in records] == [f"day-0001-{i:05d}" for i in range(3)]


def test_rewriting_a_record_replaces_it(tmp_path):
    write_record(tmp_path, make_record(roll=1.0))
    write_record(tmp_path, make_record(roll=7.0))
    assert [r.roll for r in read_records(tmp_path)] == [7.0]


def test_parquet_round_trip_and_manifest(tmp_path):
    originals = [
        make_record("day-0001-00000", "day", (0.0, -300.0, 16.0)),
        make_record("day-0001-00001", "day", (30.0, -2500.0, 130.0)),
        make_record("night-0002-00000", "night", (-80.0, -7600.0, 400.0), approach_id="placed-0002"),
    ]
    for rec in originals:
        write_record(tmp_path, rec)
    build_table(tmp_path)

    back = read_table(tmp_path)
    assert len(back) == 3
    for a, b in zip(sorted(back, key=lambda r: r.frame_id), originals, strict=True):
        assert_same(a, b)

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_frames"] == 3
    assert manifest["by_condition"] == {"day": 2, "night": 1}
    assert manifest["by_capture_mode"] == {"placed": 3}
    assert manifest["approaches"] == 2
    assert manifest["distance_histogram"]["0-500 m"] == 1
    assert manifest["distance_histogram"]["2000-3000 m"] == 1
    assert manifest["distance_histogram"]["7000-8000 m"] == 1
    assert sum(manifest["distance_histogram"].values()) == 3
    assert len(manifest["parquet_sha256"]) == 64


def test_manifest_counts_frames_beyond_the_last_bin():
    manifest = build_manifest([make_record(pos=(0.0, -9000.0, 470.0))])
    assert manifest["distance_histogram"][">= 8000 m"] == 1


def test_build_table_needs_records(tmp_path):
    with pytest.raises(ValueError, match="no records"):
        build_table(tmp_path)
