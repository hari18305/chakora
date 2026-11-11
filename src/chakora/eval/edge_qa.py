"""Label QA: how far are the labelled runway edges from the edges in the image?

For a daylight frame, finds the asphalt-to-grass boundary near the labelled left,
right and far edges and reports the offset of the label from it, in pixels.

The near edge is the painted displaced threshold, which has pavement on both
sides, so it has no asphalt-to-grass boundary and is not measured.

Offsets are signed: positive means the image boundary lies OUTSIDE the label
(the labelled runway is too small on that side).

This only works where grass meets asphalt and the grass is green, so it is a
daylight, clear-air check.
"""

from __future__ import annotations

import cv2
import numpy as np

STEP = 0.1  # profile sampling step, pixels
MIN_STEP_HEIGHT = 8.0  # smallest grey-to-green jump that counts as an edge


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
    pts = point + s[:, None] * outward
    h, w = field.shape
    if pts[:, 0].min() < 1 or pts[:, 1].min() < 1 or pts[:, 0].max() > w - 1 or pts[:, 1].max() > h - 1:
        return None  # the profile leaves the image
    prof = sample(field, pts)
    n = max(3, int(0.25 * len(s)))
    lo, hi = np.median(prof[:n]), np.median(prof[-n:])
    if hi - lo < MIN_STEP_HEIGHT:
        return None
    above = prof > (lo + hi) / 2.0
    idx = np.flatnonzero(above[1:] & ~above[:-1])
    if len(idx) == 0:
        return None
    i = idx[np.argmin(np.abs(s[idx]))]  # crossing nearest the label
    frac = ((lo + hi) / 2.0 - prof[i]) / (prof[i + 1] - prof[i])
    return float(s[i] + frac * STEP)


def edge_offsets(field, p_start, p_end, outward, width_start, width_end, t_values, reach_px: float = 8.0):
    """Offsets at points along a labelled edge; returns (t, offset) arrays of the valid ones."""
    ts, offs = [], []
    for t in t_values:
        point = p_start + t * (p_end - p_start)
        local_width = width_start + t * (width_end - width_start)
        off = boundary_offset(field, point, outward, inner=min(reach_px, 0.4 * local_width), outer=reach_px)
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


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def measure_edges(img_bgr: np.ndarray, corners_px: np.ndarray, min_points: int = 10) -> dict:
    """Offsets of the labelled edges from the image edges.

    corners_px is (4, 2): near-left, near-right, far-right, far-left.

    Returns {"left": {...} | None, "right": {...} | None, "far_end_px": float | None}, where each
    side holds near_px and far_px (the offset at the near and far corner, from a line fitted to
    the offsets along the edge), fit_rms_px and n.
    """
    field = greenness(img_bgr)
    near_l, near_r, far_r, far_l = np.asarray(corners_px, dtype=np.float64)
    w_near, w_far = np.linalg.norm(near_r - near_l), np.linalg.norm(far_r - far_l)
    t_values = np.linspace(0.05, 0.95, 60)

    out: dict = {}
    # Side edges: outward is perpendicular to the edge, pointing away from the other edge.
    for side, a, b, other in (("left", near_l, far_l, near_r), ("right", near_r, far_r, near_l)):
        along = _unit(b - a)
        normal = np.array([-along[1], along[0]])
        if normal @ (other - a) > 0:
            normal = -normal
        ts, offs = edge_offsets(field, a, b, normal, w_near, w_far, t_values)
        if len(ts) < min_points:
            out[side] = None
            continue
        near_off, far_off, rms = fit_ends(ts, offs)
        out[side] = {"near_px": near_off, "far_px": far_off, "fit_rms_px": rms, "n": int(len(ts))}

    # Far edge: outward is along the runway, past the far end.
    axis = (far_l + far_r) / 2 - (near_l + near_r) / 2
    length_px = np.linalg.norm(axis)
    outward = axis / length_px
    offs = []
    for t in np.linspace(0.25, 0.75, 15):
        off = boundary_offset(field, far_l + t * (far_r - far_l), outward, inner=min(8.0, 0.3 * length_px), outer=8.0)
        if off is not None:
            offs.append(off)
    out["far_end_px"] = float(np.median(offs)) if len(offs) >= 5 else None
    return out


def side_offsets(result: dict) -> list[float]:
    """The side-edge corner offsets from measure_edges that could be measured."""
    values = []
    for side in ("left", "right"):
        if result.get(side):
            values += [result[side]["near_px"], result[side]["far_px"]]
    return values
