"""Phase 0: project the runway into a virtual camera and draw it.

Current state: loads the runway config and draws a quadrilateral from four
given pixel points. Once geometry/ is implemented, replace PLACEHOLDER_CORNERS_PX
with the projection steps sketched below.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from chakora.config import load_runway
from chakora.viz.draw import blank_image, draw_crosshair, draw_quad

REPO_ROOT = Path(__file__).resolve().parents[1]

# Near-left, near-right, far-right, far-left. Stand-in values only.
PLACEHOLDER_CORNERS_PX = np.array([
    [560.0, 620.0],
    [720.0, 620.0],
    [655.0, 420.0],
    [625.0, 420.0],
])


def parse_points(text: str) -> np.ndarray:
    """Parse 'u1,v1 u2,v2 u3,v3 u4,v4' into a (4, 2) array."""
    pts = [tuple(float(c) for c in p.split(",")) for p in text.split()]
    arr = np.array(pts, dtype=np.float64)
    if arr.shape != (4, 2):
        raise argparse.ArgumentTypeError("need exactly four 'u,v' points")
    return arr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "runway_votv.yaml")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--points", type=parse_points, default=None,
                    help="four pixel corners as 'u1,v1 u2,v2 u3,v3 u4,v4'")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "runway.png")
    args = ap.parse_args()

    runway = load_runway(args.config)
    land = runway.landing_end
    print(f"{runway.airport} runway {runway.runway}: "
          f"{runway.length_m:.0f} m x {runway.width_m:.0f} m, "
          f"landing on {land.ident} (true heading {land.heading_deg_true:.0f} deg, "
          f"threshold displaced {land.displaced_threshold_m:.0f} m)")

    # TODO(hand-written), once geometry/ is implemented:
    #   1. corners_enu = runway_corners_enu(runway)
    #   2. K = intrinsics_from_fov(args.width, args.height, hfov_deg)
    #   3. place the aircraft 3 km out on a 3 deg glide path, on the centreline
    #   4. R, t = camera_pose_from_aircraft(...); corners_px, ok = project_points(...)
    corners_px = args.points if args.points is not None else PLACEHOLDER_CORNERS_PX

    img = blank_image(args.width, args.height)
    draw_crosshair(img)
    draw_quad(img, corners_px)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), img)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
