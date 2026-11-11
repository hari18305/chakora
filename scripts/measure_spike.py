"""Measure how far the projected runway outline is from the rendered runway in the spike frames.

Reads outputs/spike/spike.json (from fg_spike.py). The outline is re-projected from the
recorded aircraft state with the CURRENT configs, so a geometry or config change can be
re-measured without FlightGear running. The measurement itself is chakora.eval.edge_qa.

Offsets are signed: positive means the rendered boundary lies OUTSIDE the
predicted outline (the prediction is too small on that side).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from chakora.config import load_camera, load_runway
from chakora.eval.edge_qa import measure_edges
from chakora.geometry.camera import camera_pose_from_aircraft, project_points
from chakora.geometry.frames import rotation_camera_to_body
from chakora.geometry.runway import runway_corners_enu

REPO_ROOT = Path(__file__).resolve().parents[1]


def predicted_corners(record: dict, runway, cam) -> np.ndarray:
    """Runway corners projected through the recorded aircraft state."""
    R_body_cam = rotation_camera_to_body(cam.mount_pitch_deg, cam.mount_yaw_deg)
    R_cam_world, t_cam_world = camera_pose_from_aircraft(
        np.array(record["pos_enu"]), np.array(record["R_enu_body"]), R_body_cam, cam.offset_body
    )
    corners_px, in_front = project_points(runway_corners_enu(runway), R_cam_world, t_cam_world, np.array(record["K"]))
    if not in_front.all():
        raise ValueError(f"{record['name']}: not all corners are in front of the camera")
    return corners_px


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spike-dir", type=Path, default=REPO_ROOT / "outputs" / "spike")
    args = ap.parse_args()

    records = json.loads((args.spike_dir / "spike.json").read_text(encoding="utf-8"))
    runway = load_runway(REPO_ROOT / "configs" / "runway_votv.yaml")
    cam = load_camera(REPO_ROOT / "configs" / "camera.yaml")
    results = []
    for r in records:
        img = cv2.imread(str(args.spike_dir / r["image"]))
        results.append({"name": r["name"], **measure_edges(img, predicted_corners(r, runway, cam))})

    def fmt(x):
        return "   n/a" if x is None else f"{x:+6.2f}"

    print(f"{'frame':<24} {'L near':>6} {'L far':>6} {'R near':>6} {'R far':>6} {'far end':>7}   [px]")
    worst = 0.0
    for res in results:
        vals = [
            res["left"] and res["left"]["near_px"], res["left"] and res["left"]["far_px"],
            res["right"] and res["right"]["near_px"], res["right"] and res["right"]["far_px"],
            res["far_end_px"],
        ]
        worst = max([worst] + [abs(v) for v in vals if v is not None])
        print(f"{res['name']:<24} " + " ".join(fmt(v) for v in vals))
    print(f"largest offset: {worst:.2f} px")
    (args.spike_dir / "spike_measure.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
