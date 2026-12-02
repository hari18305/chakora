"""Training augmentation for runway corner keypoints.

Geometric changes (rotation, scale, shift) move the image AND the corners by the same affine
map. Photometric changes (brightness, contrast, gamma, haze, blur, noise, JPEG) touch only
the image. There is no horizontal flip: it would swap the left and right corners, and the
corner order (near-left, near-right, far-right, far-left) is what the pose solver relies on.

Coordinates are continuous, pixel centres at +0.5. OpenCV's warpAffine works in pixel-index
coordinates (centres at integers), so the continuous map is converted before warping; see
continuous_to_index_affine.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AugmentConfig:
    # Geometric
    p_affine: float = 0.8
    max_rotation_deg: float = 5.0
    scale_range: tuple[float, float] = (0.9, 1.1)
    max_shift_frac: float = 0.05  # of the image width and height
    margin_px: float = 2.0  # every corner must stay this far inside the image
    # Photometric
    p_color: float = 0.8
    brightness: float = 0.25  # multiplicative, +-
    contrast: float = 0.25  # +-
    gamma_range: tuple[float, float] = (0.7, 1.4)
    p_haze: float = 0.3
    haze_range: tuple[float, float] = (0.1, 0.5)  # blend weight towards a flat grey
    p_blur: float = 0.3
    max_blur_sigma: float = 1.5
    p_noise: float = 0.3
    max_noise_sigma: float = 6.0  # grey levels
    p_jpeg: float = 0.3
    jpeg_quality: tuple[int, int] = (40, 95)


def affine_matrix(center: tuple[float, float], rotation_deg: float, scale: float,
                  shift: tuple[float, float]) -> np.ndarray:
    """2x3 map in continuous coordinates: rotate and scale about center, then shift."""
    a = np.radians(rotation_deg)
    A = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(center, dtype=np.float64)
    b = c - A @ c + np.asarray(shift, dtype=np.float64)
    return np.hstack([A, b[:, None]])


def continuous_to_index_affine(M: np.ndarray) -> np.ndarray:
    """The same map for pixel-index coordinates: x_idx = x_cont - 0.5 on both sides."""
    A, b = M[:, :2], M[:, 2]
    return np.hstack([A, (b + A @ np.array([0.5, 0.5]) - 0.5)[:, None]])


def apply_affine(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64) @ M[:, :2].T + M[:, 2]


def warp(img: np.ndarray, corners_px: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warp the image and the corners by the continuous-coordinate map M. Outside is black,
    not reflected: a reflected border could show a second runway."""
    h, w = img.shape[:2]
    out = cv2.warpAffine(img, continuous_to_index_affine(M), (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, apply_affine(corners_px, M)


def _inside(points: np.ndarray, w: int, h: int, margin: float) -> bool:
    return bool((points[:, 0] >= margin).all() and (points[:, 0] <= w - margin).all()
                and (points[:, 1] >= margin).all() and (points[:, 1] <= h - margin).all())


def random_affine(img: np.ndarray, corners_px: np.ndarray, cfg: AugmentConfig, rng: np.random.Generator,
                  tries: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """A random rotation, scale and shift that keeps every corner in view; unchanged if none is found."""
    h, w = img.shape[:2]
    for _ in range(tries):
        M = affine_matrix(
            (w / 2.0, h / 2.0),
            rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg),
            rng.uniform(*cfg.scale_range),
            (rng.uniform(-1, 1) * cfg.max_shift_frac * w, rng.uniform(-1, 1) * cfg.max_shift_frac * h),
        )
        moved = apply_affine(corners_px, M)
        if _inside(moved, w, h, cfg.margin_px):
            return warp(img, corners_px, M)
    return img, np.asarray(corners_px, dtype=np.float64)


def photometric(img: np.ndarray, cfg: AugmentConfig, rng: np.random.Generator) -> np.ndarray:
    """Colour, haze, blur, noise and JPEG changes on a uint8 BGR image."""
    x = img.astype(np.float32)
    if rng.random() < cfg.p_color:
        x = x * (1.0 + rng.uniform(-cfg.brightness, cfg.brightness))
        mean = x.mean()
        x = (x - mean) * (1.0 + rng.uniform(-cfg.contrast, cfg.contrast)) + mean
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** rng.uniform(*cfg.gamma_range)
    if rng.random() < cfg.p_haze:
        k = rng.uniform(*cfg.haze_range)
        x = (1.0 - k) * x + k * rng.uniform(150.0, 220.0)
    if rng.random() < cfg.p_blur:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, cfg.max_blur_sigma))
    if rng.random() < cfg.p_noise:
        x = x + rng.normal(0.0, rng.uniform(0.0, cfg.max_noise_sigma), x.shape)
    out = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < cfg.p_jpeg:
        quality = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def augment(img: np.ndarray, corners_px: np.ndarray, cfg: AugmentConfig,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Full training augmentation: geometric (image and corners), then photometric (image only)."""
    corners = np.asarray(corners_px, dtype=np.float64)
    if rng.random() < cfg.p_affine:
        img, corners = random_affine(img, corners, cfg, rng)
    return photometric(img, cfg, rng), corners
