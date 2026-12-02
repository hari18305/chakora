"""Test-set evaluation of the corner detector (scripts/eval_corners.py is the entry point).

Three questions, each answered on the TEST split only:

1. How far are the predicted corners from the labels? By distance band and condition, in
   full-resolution pixels, on frames where the runway is visible.
2. What does that do to the pose? Predicted corners go through the same IPPE solver as the
   Phase 3a Monte Carlo, and the guidance errors are compared with what the Monte Carlo
   predicts for the measured corner noise.
3. Does the model know when there is no runway to see? Frames where fog or rain hides the
   runway are scored by the heatmap peak; the threshold comes from the VALIDATION split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chakora.detection.metrics import summarize
from chakora.pose.aided import AttitudePrior
from chakora.pose.covariance import rotation_from_vector
from chakora.pose.guidance import ApproachGeometry, compute_guidance
from chakora.pose.ippe import PoseError, solve_runway_pose

DIST_BANDS_M = ((0.0, 1000.0), (1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0))


def band_name(lo: float, hi: float) -> str:
    return f"{lo / 1000:g}-{hi / 1000:g} km"


def band_index(dist_m: np.ndarray) -> np.ndarray:
    """Index into DIST_BANDS_M for each distance; -1 outside every band."""
    dist_m = np.asarray(dist_m, dtype=np.float64)
    idx = np.full(dist_m.shape, -1)
    for i, (lo, hi) in enumerate(DIST_BANDS_M):
        idx[(dist_m >= lo) & (dist_m < hi)] = i
    return idx


def error_table(errors: np.ndarray, dist_m: np.ndarray, conditions: np.ndarray) -> dict:
    """{condition or "all": {band name or "all": summary}} over per-corner errors (N, 4)."""
    errors, conditions = np.asarray(errors), np.asarray(conditions)
    bands = band_index(dist_m)
    table = {}
    for cond in ["all", *sorted(set(conditions.tolist()))]:
        rows = np.ones(len(errors), dtype=bool) if cond == "all" else conditions == cond
        table[cond] = {"all": summarize(errors[rows])}
        for i, (lo, hi) in enumerate(DIST_BANDS_M):
            table[cond][band_name(lo, hi)] = summarize(errors[rows & (bands == i)])
    return table


def frame_confidence(peaks: np.ndarray) -> np.ndarray:
    """One confidence per frame: the weakest corner's heatmap peak. A frame is only as usable
    as its least certain corner, since the pose needs all four."""
    return np.asarray(peaks).min(axis=-1)


def confidence_threshold(val_confidence_visible: np.ndarray, keep_frac: float = 0.95) -> float:
    """The confidence that keeps keep_frac of the visible VALIDATION frames."""
    return float(np.quantile(np.asarray(val_confidence_visible), 1.0 - keep_frac))


def detection_rates(conf_visible: np.ndarray, conf_hidden: np.ndarray, threshold: float) -> dict:
    """Accepted fraction of visible frames (detection rate) and of hidden ones (false detections)."""
    conf_visible, conf_hidden = np.asarray(conf_visible), np.asarray(conf_hidden)
    return {
        "threshold": threshold,
        "detection_rate": float(np.mean(conf_visible >= threshold)) if conf_visible.size else float("nan"),
        "false_detection_rate": float(np.mean(conf_hidden >= threshold)) if conf_hidden.size else float("nan"),
        "n_visible": int(conf_visible.size),
        "n_hidden": int(conf_hidden.size),
    }


@dataclass(frozen=True)
class PoseResult:
    ok: bool
    loc_err_deg: float = float("nan")
    gs_err_deg: float = float("nan")
    lateral_err_m: float = float("nan")
    vertical_err_m: float = float("nan")
    along_err_m: float = float("nan")


def pose_error(corners_px: np.ndarray, record, corners_enu: np.ndarray, geom: ApproachGeometry,
               sigma_px: float = 1.0, attitude_sigma_deg: tuple[float, float, float] | None = None,
               rng: np.random.Generator | None = None) -> PoseResult:
    """Solve the pose from full-resolution corners and compare its guidance with the truth.

    With attitude_sigma_deg, the solver also gets the true attitude perturbed by that much
    noise, standing in for an inertial reference (as in the Phase 3a "with reference" runs).
    """
    prior = None
    if attitude_sigma_deg is not None:
        rng = rng or np.random.default_rng(0)
        noise = rng.normal(0.0, np.radians(attitude_sigma_deg))
        prior = AttitudePrior(record.R_enu_body @ rotation_from_vector(noise), attitude_sigma_deg)
    try:
        est = solve_runway_pose(corners_px, corners_enu, record.K, record.R_body_cam, record.cam_offset_body,
                                sigma_px=sigma_px, attitude_prior=prior).estimate
    except PoseError:
        return PoseResult(ok=False)
    truth = compute_guidance(record.pos_enu, geom)
    got = compute_guidance(est.pos_enu, geom)
    return PoseResult(
        ok=True,
        loc_err_deg=got.loc_dev_deg - truth.loc_dev_deg,
        gs_err_deg=got.gs_dev_deg - truth.gs_dev_deg,
        lateral_err_m=got.lateral_m - truth.lateral_m,
        vertical_err_m=got.vertical_m - truth.vertical_m,
        along_err_m=truth.dist_to_thr_m - got.dist_to_thr_m,
    )


def pose_table(results: list[PoseResult], dist_m: np.ndarray) -> dict:
    """RMS guidance errors and failure rate by distance band and overall."""
    bands = band_index(dist_m)

    def summary(sel: list[PoseResult]) -> dict:
        ok = [r for r in sel if r.ok]
        out = {"n": len(sel), "failed": len(sel) - len(ok)}
        for name in ("loc_err_deg", "gs_err_deg", "lateral_err_m", "vertical_err_m", "along_err_m"):
            v = np.array([getattr(r, name) for r in ok])
            out[f"rms_{name}"] = float(np.sqrt(np.mean(v**2))) if v.size else float("nan")
        return out

    table = {"all": summary(results)}
    for i, (lo, hi) in enumerate(DIST_BANDS_M):
        table[band_name(lo, hi)] = summary([r for r, b in zip(results, bands, strict=True) if b == i])
    return table


def worst_frames(errors: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k frames with the largest single-corner error, worst first."""
    return np.argsort(-np.asarray(errors).max(axis=-1))[:k]
