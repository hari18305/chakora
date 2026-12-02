"""Training set export: downscaled images and corner labels for the corner detector (Phase 2).

The captured frames are 1920x1080 PNGs of about 1.5 MB each, too large to train on directly or
to upload to a cloud GPU in bulk. Export halves them (by default) with area averaging and pads
the bottom so both sides divide by 32, which the network's downsampling needs.

Coordinates are continuous, pixel centres at +0.5 (docs/geometry.md). Area-averaging by an
integer factor maps the full-resolution pixel span [i, i+1) onto [i/f, (i+1)/f), so a corner
at continuous position x simply becomes x * scale. Bottom padding does not move anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

STRIDE_MULTIPLE = 32


@dataclass(frozen=True)
class ExportedFrame:
    frame_id: str
    split: str
    condition: str
    dist_m: float
    visibility_m: float | None  # as the simulator reported it; None if unknown
    runway_visible: bool  # see runway_visible()
    image: str  # path relative to the export directory
    corners_px: list[list[float]]  # (4, 2) in the exported image, near-left, near-right, far-right, far-left


def runway_visible(dist_m: float, visibility_m: float | None, max_ratio: float = 1.0) -> bool:
    """Whether the runway can be seen through the weather at all.

    Labels come from geometry, so a frame in fog is labelled even when the runway is hidden.
    Meteorological visibility is the distance at which contrast falls to about 5%, so beyond
    it the runway is lost in the fog (checked by eye on the v1 fog frames). Those frames are
    kept out of corner training and corner scoring, and used to measure false detections.
    """
    if visibility_m is None or not np.isfinite(visibility_m):
        return True
    return dist_m <= max_ratio * visibility_m


def padded_size(width: int, height: int, multiple: int = STRIDE_MULTIPLE) -> tuple[int, int]:
    """Smallest (width, height) at least as large as the input that divides by multiple."""
    return -(-width // multiple) * multiple, -(-height // multiple) * multiple


def downscale_frame(img: np.ndarray, corners_px: np.ndarray, scale: float,
                    multiple: int = STRIDE_MULTIPLE) -> tuple[np.ndarray, np.ndarray]:
    """Resize an image by scale (area averaging), zero-pad right and bottom to a multiple, and
    scale the corners to match. Returns (image, corners)."""
    if not 0.0 < scale <= 1.0:
        raise ValueError(f"scale must be in (0, 1], got {scale}")
    h, w = img.shape[:2]
    new_w, new_h = round(w * scale), round(h * scale)
    if abs(new_w / w - scale) > 1e-9 or abs(new_h / h - scale) > 1e-9:
        raise ValueError(f"scale {scale} does not divide the {w}x{h} image evenly")
    small = img if scale == 1.0 else cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    pad_w, pad_h = padded_size(new_w, new_h, multiple)
    out = cv2.copyMakeBorder(small, 0, pad_h - new_h, 0, pad_w - new_w, cv2.BORDER_CONSTANT, value=0)
    return out, np.asarray(corners_px, dtype=np.float64) * scale
