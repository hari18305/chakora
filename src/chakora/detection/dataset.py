"""PyTorch dataset over an exported training set (scripts/export_training_set.py).

Each item is (image, corners, meta):
    image: float32 tensor (3, H, W), RGB, normalised with the ImageNet mean and std, because
        the backbone is ImageNet-pretrained.
    corners: float32 tensor (4, 2), continuous pixel coordinates in the exported image.
    meta: {"frame_id", "condition", "dist_m"} for per-condition and per-distance evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from chakora.detection.augment import AugmentConfig, augment

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_labels(root: str | Path) -> dict:
    return json.loads((Path(root) / "labels.json").read_text(encoding="utf-8"))


def to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    """uint8 BGR (H, W, 3) -> normalised float RGB (3, H, W)."""
    rgb = img_bgr[..., ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1).copy())


class CornerDataset(Dataset):
    """Frames of one split, optionally filtered by condition and maximum distance.

    With augment set, every read draws fresh augmentation from a generator seeded by
    (seed, epoch, index), so runs are repeatable; call set_epoch() at the start of each epoch.
    """

    def __init__(self, root: str | Path, split: str, augment_cfg: AugmentConfig | None = None,
                 conditions: list[str] | None = None, max_dist_m: float | None = None, seed: int = 0,
                 visible: bool | None = True):
        """visible: True keeps frames where the runway can be seen (the default, for corner
        training and scoring), False keeps only the hidden ones, None keeps both."""
        self.root = Path(root)
        labels = load_labels(self.root)
        self.width, self.height = labels["width"], labels["height"]
        self.scale = float(labels.get("scale", 1.0))
        self.frames = [
            f for f in labels["frames"]
            if f["split"] == split
            and (conditions is None or f["condition"] in conditions)
            and (max_dist_m is None or f["dist_m"] <= max_dist_m)
            and (visible is None or f.get("runway_visible", True) == visible)
        ]
        self.augment_cfg = augment_cfg
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int):
        f = self.frames[index]
        img = cv2.imread(str(self.root / f["image"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.root / f["image"])
        corners = np.asarray(f["corners_px"], dtype=np.float64)
        if self.augment_cfg is not None:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            img, corners = augment(img, corners, self.augment_cfg, rng)
        meta = {"frame_id": f["frame_id"], "condition": f["condition"], "dist_m": float(f["dist_m"])}
        return to_tensor(img), torch.from_numpy(corners.astype(np.float32)), meta
