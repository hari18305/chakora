import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chakora.detection.augment import AugmentConfig  # noqa: E402
from chakora.detection.dataset import IMAGENET_MEAN, IMAGENET_STD, CornerDataset  # noqa: E402

FRAMES = [
    ("day-0101-00000", "train", "day", 900.0),
    ("night-0103-00000", "train", "night", 5200.0),
    ("day-0301-00000", "test", "day", 2500.0),
    ("fog-0104-00000", "train", "fog", 6000.0),  # beyond the visibility: runway hidden
]


@pytest.fixture
def export_dir(tmp_path):
    (tmp_path / "images").mkdir()
    frames = []
    for i, (frame_id, split, condition, dist) in enumerate(FRAMES):
        img = np.full((64, 96, 3), 40 * (i + 1), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "images" / f"{frame_id}.png"), img)
        frames.append({"frame_id": frame_id, "split": split, "condition": condition, "dist_m": dist,
                       "image": f"images/{frame_id}.png", "runway_visible": condition != "fog",
                       "corners_px": [[30.0, 50.0], [66.0, 50.0], [50.0, 20.0], [46.0, 20.0]]})
    labels = {"scale": 0.5, "width": 96, "height": 64, "frames": frames}
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return tmp_path


def test_split_condition_and_distance_filters(export_dir):
    assert len(CornerDataset(export_dir, "train")) == 2
    assert len(CornerDataset(export_dir, "test")) == 1
    assert len(CornerDataset(export_dir, "train", conditions=["night"])) == 1
    assert len(CornerDataset(export_dir, "train", max_dist_m=4000.0)) == 1


def test_hidden_runway_frames_are_left_out_unless_asked_for(export_dir):
    assert [f["frame_id"] for f in CornerDataset(export_dir, "train", visible=False).frames] == ["fog-0104-00000"]
    assert len(CornerDataset(export_dir, "train", visible=None)) == 3


def test_item_shapes_and_normalisation(export_dir):
    image, corners, meta = CornerDataset(export_dir, "test")[0]
    assert image.shape == (3, 64, 96) and image.dtype == torch.float32
    assert corners.shape == (4, 2) and corners.dtype == torch.float32
    assert meta == {"frame_id": "day-0301-00000", "condition": "day", "dist_m": 2500.0}
    # The test image is a flat grey of 120: undo the normalisation and check.
    rgb = image.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    np.testing.assert_allclose(rgb, 120 / 255.0, atol=1e-5)


def test_augmentation_repeats_per_epoch_and_changes_between_epochs(export_dir):
    ds = CornerDataset(export_dir, "train", augment_cfg=AugmentConfig(p_affine=1.0), seed=3)
    first = ds[0][1]
    assert torch.equal(first, ds[0][1])
    ds.set_epoch(1)
    assert not torch.equal(first, ds[0][1])


def test_batches_collate(export_dir):
    loader = torch.utils.data.DataLoader(CornerDataset(export_dir, "train"), batch_size=2)
    images, corners, meta = next(iter(loader))
    assert images.shape == (2, 3, 64, 96) and corners.shape == (2, 4, 2)
    assert list(meta["condition"]) == ["day", "night"]
