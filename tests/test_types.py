import numpy as np
import pytest

from chakora.types import CornerDetection, LightDetections, NavState, PoseEstimate


def test_pose_estimate_accepts_valid_shapes():
    est = PoseEstimate(t=0.0, pos_enu=np.zeros(3), R_enu_body=np.eye(3), method="ippe", reproj_rms_px=0.1)
    assert est.cov is None


def test_pose_estimate_rejects_bad_shapes():
    with pytest.raises(ValueError, match="pos_enu"):
        PoseEstimate(t=0.0, pos_enu=np.zeros(2), R_enu_body=np.eye(3), method="ippe", reproj_rms_px=0.0)
    with pytest.raises(ValueError, match="cov"):
        PoseEstimate(t=0.0, pos_enu=np.zeros(3), R_enu_body=np.eye(3), method="ippe",
                     reproj_rms_px=0.0, cov=np.eye(3))


def test_corner_detection_rejects_wrong_corner_count():
    with pytest.raises(ValueError, match="corners_px"):
        CornerDetection(t=0.0, corners_px=np.zeros((3, 2)), conf=np.ones(4), sigma_px=np.ones(4))


def test_light_detections_need_matching_lengths():
    LightDetections(t=0.0, blobs_px=np.zeros((5, 2)), intensity=np.ones(5))
    with pytest.raises(ValueError):
        LightDetections(t=0.0, blobs_px=np.zeros((5, 2)), intensity=np.ones(4))


def test_nav_state_covariance_is_15_states():
    kwargs = dict(t=0.0, pos_enu=np.zeros(3), vel_enu=np.zeros(3), q_enu_body=np.array([1.0, 0, 0, 0]),
                  bias_acc=np.zeros(3), bias_gyro=np.zeros(3))
    assert NavState(cov=np.eye(15), **kwargs).integrity == "ok"
    with pytest.raises(ValueError, match="cov"):
        NavState(cov=np.eye(9), **kwargs)
