"""Measure how far the projected runway outline is from the rendered runway in the spike frames.

Reads outputs/spike/spike.json (from fg_spike.py). The outline is re-projected from the
recorded aircraft state with the CURRENT configs, so a geometry or config change can be
re-measured without FlightGear running. For each frame it finds the
asphalt-to-grass boundary in the image near the predicted left, right and far
edges, and reports the offset of the predicted edge from the rendered one, in
pixels, at each corner.

The near edge is the painted displaced threshold, which has pavement on both
sides, so it has no asphalt-to-grass boundary and is not measured here.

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
from chakora.geometry.camera import camera_pose_from_aircraft, project_points
from chakora.geometry.frames import rotation_camera_to_body
from chakora.geometry.runway import runway_corners_enu

REPO_ROOT = Path(__file__).resolve().parents[1]
STEP = 0.1  # profile sampling step, pixels


def greenness(img_bgr: np.ndarray) -> np.ndarray:
    """Grass is green, asphalt and paint are grey: G minus the larger of R and B."""
    b, g, r = (img_bgr[..., i].astype(np.float32) for i in range(3))
    return g - np.maximum(r, b)


def sample(field: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear samples at continuous image coordinates (pixel centres at +0.5)."""
    xy = (pts - 0.5).astype(np.float32)
    return cv2.remap(field, xy[:, 0].reshape(-1, 1), xy[:, 1].reshape(-1, 1), cv2.INTER_LINEAR).ravel()


def boundary_offset(field: np.ndarray, point: np.ndarray, outward: np.ndarray, inner: float, outer: float):
    """Signed distance along `outward` from `point` to the asphalt-to-grass boundary, or None."""
    s = np.arange(-inner, outer + STEP, STEP)
    prof = sample(field, point + s[:, None] * outward)
    n = max(3, int(0.25 * len(s)))
    lo, hi = np.median(prof[:n]), np.median(prof[-n:])
    if hi - lo < 8.0:  # no clear grey-to-green step
        return None
    above = prof > (lo + hi) / 2.0
    idx = np.flatnonzero(above[1:] & ~above[:-1])
    if len(idx) == 0:
        return None
    i = idx[np.argmin(np.abs(s[idx]))]  # crossing nearest the prediction
    frac = ((lo + hi) / 2.0 - prof[i]) / (prof[i + 1] - prof[i])
    return float(s[i] + frac * STEP)


def edge_offsets(field, p_start, p_end, outward, width_start, width_end, t_values):
    """Offsets at points along a predicted edge; returns (t, offset) arrays of the valid ones."""
    ts, offs = [], []
    for t in t_values:
        point = p_start + t * (p_end - p_start)
        local_width = width_start + t * (width_end - width_start)
        off = boundary_offset(field, point, outward, inner=min(8.0, 0.4 * local_width), outer=8.0)
        if off is not None:
            ts.append(t)
            offs.append(off)
    return np.array(ts), np.array(offs)


def fit_ends(ts: np.ndarray, offs: np.ndarray) -> tuple[float, float, float]:
    """Robust line fit offset(t); returns offset at t=0, at t=1, and residual RMS."""
    keep = np.abs(offs - np.median(offs)) < 3.0
    b, a = np.polyfit(ts[keep], offs[keep], 1)
    resid = offs[keep] - (a + b * ts[keep])
    return float(a), float(a + b), float(np.sqrt(np.mean(resid**2)))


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


def measure(record: dict, spike_dir: Path, runway, cam) -> dict:
    img = cv2.imread(str(spike_dir / record["image"]))
    field = greenness(img)
    near_l, near_r, far_r, far_l = predicted_corners(record, runway, cam)

    def unit(v):
        return v / np.linalg.norm(v)

    w_near, w_far = np.linalg.norm(near_r - near_l), np.linalg.norm(far_r - far_l)
    t_values = np.linspace(0.05, 0.95, 60)

    out = {"name": record["name"]}
    # Side edges: outward is perpendicular to the edge, pointing away from the other edge.
    for side, a, b, other in (("left", near_l, far_l, near_r), ("right", near_r, far_r, near_l)):
        along = unit(b - a)
        normal = np.array([-along[1], along[0]])
        if normal @ (other - a) > 0:
            normal = -normal
        ts, offs = edge_offsets(field, a, b, normal, w_near, w_far, t_values)
        if len(ts) < 10:
            out[side] = None
            continue
        near_off, far_off, rms = fit_ends(ts, offs)
        out[side] = {"near_px": near_off, "far_px": far_off, "fit_rms_px": rms, "n": int(len(ts))}

    # Far edge: outward is along the runway, past the far end.
    outward = unit((far_l + far_r) / 2 - (near_l + near_r) / 2)
    length_px = np.linalg.norm((far_l + far_r) / 2 - (near_l + near_r) / 2)
    offs = []
    for t in np.linspace(0.25, 0.75, 15):
        off = boundary_offset(field, far_l + t * (far_r - far_l), outward, inner=min(8.0, 0.3 * length_px), outer=8.0)
        if off is not None:
            offs.append(off)
    out["far_end_px"] = float(np.median(offs)) if len(offs) >= 5 else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spike-dir", type=Path, default=REPO_ROOT / "outputs" / "spike")
    args = ap.parse_args()

    records = json.loads((args.spike_dir / "spike.json").read_text(encoding="utf-8"))
    runway = load_runway(REPO_ROOT / "configs" / "runway_votv.yaml")
    cam = load_camera(REPO_ROOT / "configs" / "camera.yaml")
    results = [measure(r, args.spike_dir, runway, cam) for r in records]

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
