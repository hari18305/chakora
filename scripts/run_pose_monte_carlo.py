"""Phase 3a: Monte Carlo of pose error from noisy synthetic runway corners.

Writes results/phase3a.md (tables), results/phase3a.json (raw numbers) and two
plots. Everything is seeded, so re-running reproduces the files exactly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from chakora.config import load_camera, load_runway  # noqa: E402
from chakora.eval.monte_carlo import PointResult, Scene, run_sweep, true_pose  # noqa: E402
from chakora.geometry.camera import intrinsics_from_fov  # noqa: E402
from chakora.geometry.frames import rotation_camera_to_body  # noqa: E402
from chakora.geometry.runway import runway_corners_enu  # noqa: E402
from chakora.pose.covariance import pose_covariance, position_covariance_known_attitude  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

DISTANCES_M = [500.0, 1000.0, 2000.0, 3000.0, 4000.0, 6000.0, 8000.0]
SIGMAS_PX = [0.5, 1.0, 2.0, 4.0]

# BUILD_PLAN section 2, small-angle budget at 1 px: distance -> (range error, lateral error), metres.
BUDGET_1PX = {1000.0: (15.0, 0.5), 2000.0: (60.0, 1.0), 4000.0: (240.0, 2.0)}

# Assumed accuracy of an attitude reference: roll, pitch, yaw one-sigma in degrees. Roll and pitch
# are referenced to gravity; yaw is a heading sensor. Phase 5 replaces this with the filter's own estimate.
AHRS_SIGMA_DEG = (0.2, 0.2, 1.0)

# One hue, light to dark, for the ordered noise levels (validated as an ordinal ramp on SURFACE).
SIGMA_COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6b68", "#e4e4e0"


def by_sigma(results: list[PointResult], sigma: float) -> list[PointResult]:
    return sorted((r for r in results if r.sigma_px == sigma), key=lambda r: r.dist_m)


def style_axis(ax, title: str, ylabel: str | None) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([500, 1000, 2000, 4000, 8000], ["0.5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("Distance to threshold (km)", color=MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_panels(results, panels, ylabel: str, title: str, path: Path) -> None:
    """One panel per quantity; markers are Monte Carlo, lines are the covariance prediction where one exists."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.2), sharey=True, facecolor=SURFACE)
    for ax, (name, mc_attr, pred_attr) in zip(np.atleast_1d(axes), panels, strict=True):
        style_axis(ax, name, ylabel if ax is np.atleast_1d(axes)[0] else None)
        for sigma, color in zip(SIGMAS_PX, SIGMA_COLORS, strict=True):
            pts = by_sigma(results, sigma)
            dist = [r.dist_m for r in pts]
            mc = [getattr(r, mc_attr) for r in pts]
            if pred_attr:
                ax.plot(dist, [getattr(r, pred_attr) for r in pts], color=color, linewidth=2)
                ax.plot(dist, mc, linestyle="none", marker="o", markersize=7, color=color,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{sigma:g} px")
            else:
                ax.plot(dist, mc, color=color, linewidth=2, marker="o", markersize=7,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{sigma:g} px")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Corner noise (1 sigma)", loc="upper right", ncols=len(SIGMAS_PX),
               frameon=False, fontsize=9, title_fontsize=9, labelcolor=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def write_report(results: list[PointResult], aided: list[PointResult], bounds: dict, n_trials: int, seed: int,
                 cam, runway, out: Path) -> None:
    one_px = by_sigma(results, 1.0)
    aided_by_dist = {r.dist_m: r for r in aided}

    budget_rows, why_rows = [], []
    for r in one_px:
        a, b = aided_by_dist[r.dist_m], bounds[r.dist_m]
        if r.dist_m in BUDGET_1PX:
            b_range, b_lat = BUDGET_1PX[r.dist_m]
            budget_rows.append([f"{r.dist_m / 1000:g} km", f"{b_lat:g}", f"{b['lateral_m']:.2f}",
                                f"{a.rms_lateral_m:.2f}", f"{r.rms_lateral_m:.2f}",
                                f"{b_range:g}", f"{a.rms_along_m:.1f}", f"{r.rms_along_m:.1f}"])
        why_rows.append([f"{r.dist_m / 1000:g}", f"{b['height_m']:.0f}", f"{b['roll_deg']:.2f}",
                         f"{b['height_m'] * np.radians(b['roll_deg']):.2f}", f"{r.rms_lateral_m:.2f}",
                         f"{a.rms_lateral_m:.2f}", f"{r.rms_vertical_m:.2f}", f"{a.rms_vertical_m:.2f}",
                         f"{r.rms_loc_deg:.3f}", f"{a.rms_loc_deg:.3f}"])

    full_rows = [[f"{r.dist_m / 1000:g}", f"{r.sigma_px:g}", f"{r.rms_lateral_m:.2f}", f"{r.rms_along_m:.1f}",
                  f"{r.rms_vertical_m:.2f}", f"{r.rms_loc_deg:.3f}", f"{r.rms_gs_deg:.3f}",
                  f"{r.rms_attitude_deg:.2f}"] for r in sorted(results, key=lambda r: (r.sigma_px, r.dist_m))]

    # Covariance check on the points where every trial produced the right solution.
    clean = [r for r in results if r.n_failed == 0 and r.n_wrong == 0]
    ratios = [(r, max(abs(r.rms_lateral_m / r.pred_lateral_m - 1), abs(r.rms_along_m / r.pred_along_m - 1),
                      abs(r.rms_vertical_m / r.pred_vertical_m - 1))) for r in clean]
    worst_r, worst = max(ratios, key=lambda x: x[1])
    within = sum(1 for _, x in ratios if x <= 0.2)

    amb_rows = [[f"{r.dist_m / 1000:g}", f"{r.sigma_px:g}", f"{100 * r.n_failed / r.n_trials:.1f}%",
                 f"{100 * r.n_wrong / r.n_trials:.1f}%"] for r in sorted(results, key=lambda r: (r.sigma_px, r.dist_m))
                if r.n_failed or r.n_wrong]

    amb_table = "No point had a failure or a wrong pick."
    if amb_rows:
        amb_table = table(["Distance (km)", "Noise (px)", "Failed", "Wrong"], amb_rows)

    text = f"""# Phase 3a: pose from synthetic corners

Generated by `scripts/run_pose_monte_carlo.py`. Do not edit by hand.

- Runway: {runway.airport} {runway.landing_end.ident}, labelled width {runway.label_width_m:.2f} m
- Camera: {cam.width_px}x{cam.height_px}, {cam.hfov_deg:g} deg horizontal FOV, tilt {cam.mount_pitch_deg:g} deg
- True poses: on the centreline and a 3 deg glide path, wings level, pointing along the runway
- Noise: independent Gaussian on each corner coordinate; {n_trials} trials per point; seed {seed}
- Solver: IPPE, each candidate refined by minimising reprojection error; optionally with an attitude prior

All errors are RMS over the trials that returned a pose.

## Against the plan's small-angle budget (1 px noise)

- "Attitude known" is the bound from the covariance with the attitude fixed at its true value.
- "With reference" gives the solver a roll, pitch and yaw measurement with one-sigma errors of
  {AHRS_SIGMA_DEG[0]:g}, {AHRS_SIGMA_DEG[1]:g} and {AHRS_SIGMA_DEG[2]:g} deg.
- "Vision only" uses the corners alone.

{table(["Distance", "Lateral budget (m)", "Lateral, attitude known (m)", "Lateral, with reference (m)",
        "Lateral, vision only (m)", "Range budget (m)", "Range, with reference (m)", "Range, vision only (m)"],
       budget_rows)}

Range meets the budget. Lateral meets it only if the attitude is known exactly, which is what the
small-angle budget assumes.

## Why lateral error exceeds the budget

Four corners of a long, narrow runway fix the direction to the runway well but the camera's roll
poorly. A roll error swings the estimated position sideways by about (height above the runway) x
(roll error), and that product accounts for most of the vision-only lateral error.

{table(["Distance (km)", "Height (m)", "Roll sigma, vision only (deg)", "Height x roll (m)",
        "Lateral, vision only (m)", "Lateral, with reference (m)", "Vertical, vision only (m)",
        "Vertical, with reference (m)", "Localizer, vision only (deg)", "Localizer, with reference (deg)"],
       why_rows)}

An attitude reference removes the roll part. What remains is the trade between lateral position and
yaw: vision alone already measures yaw to a few hundredths of a degree, far better than a
{AHRS_SIGMA_DEG[2]:g} deg heading sensor, so the reference cannot improve it. Closing the rest of the gap
needs the filter to carry yaw between frames (Phase 5).

## Error against distance

![Position error against distance](phase3a_position_error.png)

Markers are Monte Carlo; lines are the first-order covariance prediction.

![Guidance error against distance](phase3a_guidance_error.png)

{table(["Distance (km)", "Noise (px)", "Lateral (m)", "Range (m)", "Vertical (m)", "Localizer (deg)",
        "Glideslope (deg)", "Attitude (deg)"], full_rows)}

## Predicted covariance against Monte Carlo spread

Compared on the {len(clean)} of {len(results)} points where every trial returned the correct solution.
{within} of those {len(clean)} agree within 20% on all three position axes. The largest disagreement is
{100 * worst:.0f}%, at {worst_r.dist_m / 1000:g} km with {worst_r.sigma_px:g} px noise.

## Ambiguity and failures

"Failed" means no physically plausible pose was found. "Wrong" means the other IPPE candidate was
closer to the truth than the one chosen. Points not listed had neither.

{amb_table}
"""
    out.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results")
    args = ap.parse_args()

    runway = load_runway(REPO_ROOT / "configs" / "runway_votv.yaml")
    cam = load_camera(REPO_ROOT / "configs" / "camera.yaml")
    scene = Scene(
        corners_enu=runway_corners_enu(runway),
        K=intrinsics_from_fov(cam.width_px, cam.height_px, cam.hfov_deg),
        R_body_cam=rotation_camera_to_body(cam.mount_pitch_deg, cam.mount_yaw_deg),
        cam_offset_body=cam.offset_body,
    )
    results = run_sweep(scene, DISTANCES_M, SIGMAS_PX, args.trials, args.seed)
    aided = run_sweep(scene, DISTANCES_M, [1.0], args.trials, args.seed + 1, attitude_sigma_deg=AHRS_SIGMA_DEG)

    geom = scene.approach
    bounds = {}
    for dist in DISTANCES_M:
        pos, R_enu_body = true_pose(scene, dist)
        pose_args = (pos, R_enu_body, scene.corners_enu, scene.K, scene.R_body_cam, scene.cam_offset_body)
        known = position_covariance_known_attitude(*pose_args)
        roll_var = geom.axis_enu @ pose_covariance(*pose_args)[3:, 3:] @ geom.axis_enu  # rotation about the nose
        bounds[dist] = {
            "lateral_m": float(np.sqrt(geom.right_enu @ known @ geom.right_enu)),
            "roll_deg": float(np.degrees(np.sqrt(roll_var))),
            "height_m": float(pos[2] - geom.threshold_enu[2]),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "phase3a.json").write_text(
        json.dumps({
            "vision_only": [r.as_dict() for r in results],
            "with_attitude_reference": [r.as_dict() for r in aided],
            "known_attitude_bounds": {str(k): v for k, v in bounds.items()},
        }, indent=2), encoding="utf-8", newline="\n"
    )
    plot_panels(results, [("Lateral", "rms_lateral_m", "pred_lateral_m"), ("Range", "rms_along_m", "pred_along_m"),
                          ("Vertical", "rms_vertical_m", "pred_vertical_m")],
                "RMS error (m)", "Position error from four noisy runway corners",
                args.out / "phase3a_position_error.png")
    plot_panels(results, [("Localizer deviation", "rms_loc_deg", None), ("Glideslope deviation", "rms_gs_deg", None)],
                "RMS error (deg)", "Guidance error from four noisy runway corners",
                args.out / "phase3a_guidance_error.png")
    write_report(results, aided, bounds, args.trials, args.seed, cam, runway, args.out / "phase3a.md")
    print(f"wrote {args.out / 'phase3a.md'}")


if __name__ == "__main__":
    main()
