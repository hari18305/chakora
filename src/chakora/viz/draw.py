"""Image overlays."""

from __future__ import annotations

import cv2
import numpy as np


def blank_image(width_px: int, height_px: int, color: tuple[int, int, int] = (40, 40, 40)) -> np.ndarray:
    """Return a solid BGR image of the given size."""
    img = np.empty((height_px, width_px, 3), dtype=np.uint8)
    img[:] = color
    return img


def draw_quad(
    img: np.ndarray,
    corners_px: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    label_corners: bool = True,
) -> np.ndarray:
    """Draw a closed quadrilateral on img in place and return it.

    corners_px is a (4, 2) array of (u, v) pixels, in drawing order.
    Sub-pixel coordinates are drawn with 4 bits of fractional precision.
    """
    corners_px = np.asarray(corners_px, dtype=np.float64)
    if corners_px.shape != (4, 2):
        raise ValueError(f"expected (4, 2) corners, got {corners_px.shape}")

    shift = 4
    pts = np.round(corners_px * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness,
                  lineType=cv2.LINE_AA, shift=shift)

    if label_corners:
        for i, (u, v) in enumerate(corners_px):
            cv2.circle(img, (int(round(u)), int(round(v))), 4, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(img, str(i), (int(round(u)) + 6, int(round(v)) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_crosshair(img: np.ndarray, color: tuple[int, int, int] = (120, 120, 120)) -> np.ndarray:
    """Draw lines through the image centre, useful for checking the principal point."""
    h, w = img.shape[:2]
    cv2.line(img, (w // 2, 0), (w // 2, h - 1), color, 1)
    cv2.line(img, (0, h // 2), (w - 1, h // 2), color, 1)
    return img
