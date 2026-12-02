"""Corner detection metrics.

Errors are Euclidean distances per corner. They are reported in FULL-RESOLUTION pixels
(1920x1080), the units of the pose Monte Carlo in results/phase3a.md, so a detector error
can be read straight off those curves. The exported images are smaller by the export scale.
"""

from __future__ import annotations

import numpy as np

PCK_THRESHOLDS_PX = (2.0, 5.0)


def corner_errors(pred: np.ndarray, truth: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """(N, 4, 2) predicted and true corners in exported pixels -> (N, 4) errors in full-res pixels."""
    return np.linalg.norm(np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64), axis=-1) / scale


def summarize(errors: np.ndarray) -> dict[str, float]:
    """Median, RMS, 95th percentile and PCK over every corner of every frame."""
    e = np.asarray(errors, dtype=np.float64).ravel()
    if e.size == 0:
        return {"n_corners": 0}
    out = {
        "n_corners": int(e.size),
        "median_px": float(np.median(e)),
        "rms_px": float(np.sqrt(np.mean(e**2))),
        "p95_px": float(np.percentile(e, 95)),
    }
    for t in PCK_THRESHOLDS_PX:
        out[f"pck@{t:g}px"] = float(np.mean(e <= t))
    return out
