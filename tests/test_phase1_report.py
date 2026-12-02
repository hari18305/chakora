import json

import numpy as np

from chakora.dataset.records import write_record
from chakora.dataset.splits import Batch
from chakora.eval.phase1_report import batch_audit, build_report, condition_summary, distance_histogram
from chakora.types import FrameRecord

BATCHES = [Batch("day", 101, 10, "train"), Batch("day", 301, 4, "test"), Batch("fog", 104, 6, "train")]


def add_frame(dataset_dir, batch, index, dist=2000.0, vis=30000.0, sun=55.0, files=True):
    frame_id = batch.frame_id(index)
    rec = FrameRecord(
        frame_id=frame_id, approach_id=batch.approach_id, capture_mode="placed", t_sim=1.0,
        image_path=f"images/{frame_id}.png", lat=8.5, lon=76.9, alt_msl=100.0, roll=0.0, pitch=0.0,
        heading_true=135.8, pos_enu=np.array([0.0, -dist, 100.0]), R_enu_body=np.eye(3), K=np.eye(3),
        R_body_cam=np.eye(3), cam_offset_body=np.zeros(3), corners_px=np.zeros((4, 2)),
        corners_visible=np.ones(4, dtype=bool), mask_path=f"masks/{frame_id}.png",
        condition=batch.condition, visibility_m=vis, sun_elev_deg=sun,
    )
    write_record(dataset_dir, rec)
    if files:
        for rel in (rec.image_path, rec.mask_path):
            path = dataset_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
    return rec


def make_dataset(tmp_path):
    for i in range(3):
        add_frame(tmp_path, BATCHES[0], i, dist=300.0 + 2500.0 * i)
    add_frame(tmp_path, BATCHES[1], 0, dist=7500.0)
    add_frame(tmp_path, BATCHES[2], 0, vis=1500.0)
    add_frame(tmp_path, BATCHES[2], 1, vis=4200.0, files=False)
    (tmp_path / "rejected.txt").write_text("day-0101-00003\nfog-0104-00002\nfog-0104-00003\n", encoding="utf-8")
    return tmp_path


def test_audit_counts_saved_rejected_and_missing(tmp_path):
    from chakora.dataset.records import read_records

    d = make_dataset(tmp_path)
    rows = {(a["condition"], a["split"]): a for a in batch_audit(d, BATCHES, read_records(d))}
    assert rows[("day", "train")] == {"condition": "day", "split": "train", "seed": 101, "planned": 10,
                                      "saved": 3, "rejected": 1, "attempted": 4, "missing_files": 0}
    assert rows[("day", "test")]["saved"] == 1 and rows[("day", "test")]["rejected"] == 0
    assert rows[("fog", "train")]["saved"] == 2 and rows[("fog", "train")]["rejected"] == 2
    assert rows[("fog", "train")]["missing_files"] == 1


def test_histogram_and_condition_summary(tmp_path):
    from chakora.dataset.records import read_records

    records = read_records(make_dataset(tmp_path))
    hist = distance_histogram(records)
    assert hist["day"]["0-500"] == 1 and hist["day"]["2000-3000"] == 1 and hist["day"]["7000-8000"] == 1
    assert sum(hist["day"].values()) == 4 and sum(hist["fog"].values()) == 2
    fog = next(c for c in condition_summary(records) if c["condition"] == "fog")
    assert (fog["vis_min"], fog["vis_max"], fog["frames"]) == (1500.0, 4200.0, 2)


def test_report_text(tmp_path):
    d = make_dataset(tmp_path)
    text = build_report(d, BATCHES, dataset_name="v1")
    assert "Capture is partial: 9 of 20 planned frames attempted (45.0%)." in text
    assert "| day | train | 101 | 10 | 3 | 1 | 6 |" in text
    assert "Saved frames with a missing image or mask file: 1." in text
    assert "Not run yet" in text and "Not captured yet." in text

    (d / "label_qa.json").write_text(json.dumps({"summary": {
        "frames_measured": 50, "side_rms_px": 0.86, "side_mean_px": -0.39, "side_max_abs_px": 4.37,
        "far_end_median_px": -0.77, "side_rms_px_by_distance": {"under 1 km": 1.72, "1-4 km": 0.68, "over 4 km": None},
    }}), encoding="utf-8")
    text = build_report(d, BATCHES)
    assert "| under 1 km | 1.72 |" in text and "| over 4 km | n/a |" in text and "| All | 0.86 |" in text
    assert "Not run yet" not in text


def test_complete_dataset_says_so(tmp_path):
    batch = Batch("day", 1, 2, "train")
    add_frame(tmp_path, batch, 0)
    add_frame(tmp_path, batch, 1)
    assert "Capture is complete: 2 frames." in build_report(tmp_path, [batch])
