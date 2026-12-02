from pathlib import Path
from types import SimpleNamespace

import pytest

from chakora.dataset.sampler import sample_poses
from chakora.dataset.splits import Batch, assign_splits, load_batches, split_by_approach

SPLITS_YAML = Path(__file__).resolve().parents[1] / "configs" / "splits.yaml"


def test_project_splits_load_and_meet_the_plan_targets():
    batches = load_batches(SPLITS_YAML)
    totals: dict[str, int] = {}
    for b in batches:
        totals[b.condition] = totals.get(b.condition, 0) + b.n
    assert totals == {"day": 8000, "dusk": 4000, "night": 8000, "fog": 4000, "rain": 2000}
    for condition in totals:
        assert {b.split for b in batches if b.condition == condition} == {"train", "val", "test"}


def test_no_two_batches_share_poses():
    batches = load_batches(SPLITS_YAML)
    assert len({b.seed for b in batches}) == len(batches)
    # Different seeds give different poses even for the same count.
    a, b = sample_poses(50, batches[0].seed), sample_poses(50, batches[1].seed)
    assert not set(a) & set(b)


def test_ids_match_the_capture_naming():
    b = Batch("fog", 104, 3200, "train")
    assert b.approach_id == "placed-fog-0104"
    assert b.frame_id(7) == "fog-0104-00007"


def test_records_are_grouped_by_their_batch():
    batches = [Batch("day", 1, 10, "train"), Batch("day", 2, 5, "test")]
    records = [SimpleNamespace(frame_id=f"day-000{s}-0000{i}", approach_id=f"placed-day-000{s}")
               for s in (1, 2) for i in range(3)]
    out = assign_splits(records, batches)
    assert [len(out[k]) for k in ("train", "val", "test")] == [3, 0, 3]
    assert split_by_approach(batches) == {"placed-day-0001": "train", "placed-day-0002": "test"}


def test_unknown_approach_is_an_error():
    rec = SimpleNamespace(frame_id="x", approach_id="placed-day-0099")
    with pytest.raises(KeyError, match="placed-day-0099"):
        assign_splits([rec], [Batch("day", 1, 10, "train")])


@pytest.mark.parametrize("line, message", [
    ("  - {condition: day, seed: 1, n: 10, split: train}", "own seed"),
    ("  - {condition: day, seed: 2, n: 10, split: holdout}", "split must be"),
    ("  - {condition: snow, seed: 2, n: 10, split: test}", "unknown condition"),
    ("  - {condition: day, seed: 2, n: 0, split: test}", "positive"),
])
def test_bad_definitions_are_rejected(tmp_path, line, message):
    path = tmp_path / "splits.yaml"
    path.write_text("batches:\n  - {condition: day, seed: 1, n: 10, split: train}\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_batches(path)
