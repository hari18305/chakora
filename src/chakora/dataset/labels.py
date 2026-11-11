"""Auto-labels from known geometry: corner pixels, visibility flags and a runway mask.

Labels come from projecting the known runway through the true aircraft pose, so
they are exact up to the geometry model. Pixel coordinates are continuous, with
the image spanning 0..width and pixel centres at +0.5 (see docs/geometry.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chakora.geometry.camera import camera_pose_from_aircraft, project_points

NEAR_PLANE_M = 0.5  # clip the runway polygon this far in front of the camera
MASK_SHIFT = 4  # sub-pixel bits for mask rasterisation
MASK_SUPERSAMPLE = 4  # rasterise the mask at this multiple of the image resolution


@dataclass(frozen=True)
class Labels:
    corners_px: np.ndarray  # (4, 2); NaN where the corner is behind the camera
    corners_visible: np.ndarray  # (4,) bool: in front of the camera and inside the image
    polygon_px: np.ndarray  # (N, 2) runway outline in front of the camera; may extend outside the image
    mask_area_px: float  # runway pixels inside the image
    usable: bool  # False when the runway is (almost) entirely off-image


def _clip_to_near_plane(points_cam: np.ndarray, near: float) -> np.ndarray:
    """Sutherland-Hodgman clip of a polygon (N, 3, camera axes) against the plane z = near."""
    out = []
    n = len(points_cam)
    for i in range(n):
        a, b = points_cam[i], points_cam[(i + 1) % n]
        a_in, b_in = a[2] >= near, b[2] >= near
        if a_in:
            out.append(a)
        if a_in != b_in:
            t = (near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out).reshape(-1, 3)


def render_mask(polygon_px: np.ndarray, width: int, height: int) -> np.ndarray:
    """Filled runway mask (height, width), uint8 0 or 255, from a continuous-coordinate polygon."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(polygon_px) < 3:
        return mask
    # Clamp far-off vertices so the fixed-point coordinates cannot overflow.
    limit = 8.0 * max(width, height)
    poly = np.clip(np.asarray(polygon_px, dtype=np.float64), -limit, limit)

    # Work only on the part of the image the polygon touches.
    x0, y0 = np.maximum(np.floor(poly.min(axis=0)).astype(int), 0)
    x1 = min(int(np.ceil(poly[:, 0].max())), width)
    y1 = min(int(np.ceil(poly[:, 1].max())), height)
    if x1 <= x0 or y1 <= y0:
        return mask

    # cv2.fillPoly paints every pixel the outline touches, which fattens a thin runway by about
    # half a pixel all round. Rasterise at MASK_SUPERSAMPLE times the resolution and keep the
    # pixels that are at least half covered.
    s = MASK_SUPERSAMPLE
    fine = np.zeros(((y1 - y0) * s, (x1 - x0) * s), dtype=np.uint8)
    pts = (poly - [x0, y0]) * s - 0.5  # continuous coordinates to fine-grid pixel-centre coordinates
    pts = np.round(pts * (1 << MASK_SHIFT)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(fine, [pts], 255, lineType=cv2.LINE_8, shift=MASK_SHIFT)
    coverage = fine.reshape(y1 - y0, s, x1 - x0, s).mean(axis=(1, 3))
    mask[y0:y1, x0:x1] = np.where(coverage >= 127.5, 255, 0).astype(np.uint8)
    return mask


def label_frame(
    pos_enu: np.ndarray,
    R_enu_body: np.ndarray,
    corners_enu: np.ndarray,
    K: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None,
    width: int,
    height: int,
    min_area_px: float = 16.0,
) -> Labels:
    """Labels for one frame from the true aircraft pose."""
    R_cam_world, t_cam_world = camera_pose_from_aircraft(pos_enu, R_enu_body, R_body_cam, cam_offset_body)
    corners_px, in_front = project_points(corners_enu, R_cam_world, t_cam_world, K)

    inside = np.zeros(4, dtype=bool)
    inside[in_front] = (
        (corners_px[in_front, 0] >= 0.0) & (corners_px[in_front, 0] < width)
        & (corners_px[in_front, 1] >= 0.0) & (corners_px[in_front, 1] < height)
    )

    corners_cam = np.asarray(corners_enu) @ R_cam_world.T + t_cam_world
    clipped = _clip_to_near_plane(corners_cam, NEAR_PLANE_M)
    if len(clipped) >= 3:
        homogeneous = clipped @ np.asarray(K).T
        polygon_px = homogeneous[:, :2] / homogeneous[:, 2:3]
    else:
        polygon_px = np.zeros((0, 2))

    area = float(np.count_nonzero(render_mask(polygon_px, width, height)))
    return Labels(
        corners_px=corners_px,
        corners_visible=inside,
        polygon_px=polygon_px,
        mask_area_px=area,
        usable=area >= min_area_px,
    )
