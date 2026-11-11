import numpy as np
import pytest

from chakora.dataset.sampler import CorridorConfig, PoseSample, sample_poses, sample_to_pose
from chakora.pose.guidance import ApproachGeometry

GEOM = ApproachGeometry(np.zeros(3), np.array([0.0, 1.0, 0.0]), loc_origin_along_m=3000.0)  # runway points north


def test_same_seed_gives_same_poses_and_different_seed_differs():
    a, b, c = sample_poses(50, seed=3), sample_poses(50, seed=3), sample_poses(50, seed=4)
    assert a == b
    assert a != c


def test_all_samples_are_inside_the_corridor():
    cfg = CorridorConfig()
    for s in sample_poses(2000, seed=0, cfg=cfg):
        assert cfg.dist_min_m <= s.dist_m <= cfg.dist_max_m
        assert abs(s.lateral_m) <= cfg.lateral_max_m(s.dist_m) + 1e-9
        assert abs(s.roll_deg) <= cfg.roll_deg and abs(s.crab_deg) <= cfg.crab_deg
        assert cfg.pitch_min_deg <= s.pitch_deg <= cfg.pitch_max_deg
        glide = np.degrees(np.arctan2(s.height_m, s.dist_m))
        assert cfg.glide_path_deg - cfg.glide_dev_deg - 1e-9 <= glide or s.height_m == cfg.min_height_m
        assert glide <= cfg.glide_path_deg + cfg.glide_dev_deg + 1e-9 or s.height_m == cfg.min_height_m
        assert s.height_m >= cfg.min_height_m


def test_distance_is_stratified_evenly():
    cfg = CorridorConfig(n_dist_bins=16)
    samples = sample_poses(1600, seed=1, cfg=cfg)
    counts, _ = np.histogram([s.dist_m for s in samples], bins=np.linspace(cfg.dist_min_m, cfg.dist_max_m, 17))
    assert (counts == 100).all()


def test_a_partial_capture_still_covers_every_distance():
    # The order is shuffled, so the first 10% is not all from the near bins.
    cfg = CorridorConfig(n_dist_bins=8)
    first = sample_poses(800, seed=2, cfg=cfg)[:80]
    counts, _ = np.histogram([s.dist_m for s in first], bins=np.linspace(cfg.dist_min_m, cfg.dist_max_m, 9))
    assert (counts > 0).all()


def test_lateral_limit_widens_with_distance():
    cfg = CorridorConfig()
    assert cfg.lateral_max_m(cfg.dist_min_m) == pytest.approx(cfg.lateral_near_m)
    assert cfg.lateral_max_m(cfg.dist_max_m) == pytest.approx(cfg.lateral_far_m)
    samples = sample_poses(4000, seed=5, cfg=cfg)
    near = max(abs(s.lateral_m) for s in samples if s.dist_m < 1000)
    far = max(abs(s.lateral_m) for s in samples if s.dist_m > 7000)
    assert far > 2 * near


def test_offsets_are_centred():
    samples = sample_poses(4000, seed=6)
    for attr in ("lateral_m", "roll_deg", "crab_deg"):
        values = np.array([getattr(s, attr) for s in samples])
        assert abs(values.mean()) < 0.1 * values.std()


def test_sample_to_pose_places_the_aircraft():
    sample = PoseSample(dist_m=2000.0, lateral_m=40.0, height_m=100.0, roll_deg=5.0, pitch_deg=-2.0, crab_deg=6.0)
    pos, roll, pitch, heading = sample_to_pose(sample, GEOM)
    np.testing.assert_allclose(pos, [40.0, -2000.0, 100.0])  # right of a north runway is east
    assert (roll, pitch) == (5.0, -2.0)
    assert heading == pytest.approx(6.0)


def test_heading_wraps_into_0_360():
    sample = PoseSample(1000.0, 0.0, 50.0, 0.0, 0.0, crab_deg=-8.0)
    assert sample_to_pose(sample, GEOM)[3] == pytest.approx(352.0)


@pytest.mark.parametrize("kwargs", [
    {"dist_min_m": 0.0}, {"dist_min_m": 9000.0}, {"n_dist_bins": 0}, {"glide_dev_deg": 3.0},
])
def test_bad_corridor_is_rejected(kwargs):
    with pytest.raises(ValueError):
        CorridorConfig(**kwargs)
