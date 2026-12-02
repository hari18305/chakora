"""Phase 2: score trained corner detectors on the TEST split and write results/phase2.*.

    python scripts/eval_corners.py --run pretrained=runs/corners_r18 --run scratch=runs/corners_r18_scratch

The first --run is the main model; the others are compared with it. Each run directory needs
best.pt from scripts/train_corners.py. Writes:

    results/phase2.md                    tables
    results/phase2.json                  every number
    results/phase2_corner_error.png      median corner error by distance, per condition
    results/phase2_localizer_error.png   end-to-end localizer error against the Monte Carlo
    results/phase2_failures.png          the worst test frames

The test split is used here and nowhere else. The confidence threshold for "no runway" is
set on the validation split. Quick check with an untrained run: --max-batches 2 --out <tmp>.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from chakora.dataset.records import read_table  # noqa: E402
from chakora.detection.dataset import CornerDataset  # noqa: E402
from chakora.detection.evaluate import (  # noqa: E402
    DIST_BANDS_M,
    band_name,
    confidence_threshold,
    detection_rates,
    error_table,
    frame_confidence,
    pose_error,
    pose_table,
    worst_frames,
)
from chakora.detection.metrics import corner_errors  # noqa: E402
from chakora.detection.model import CornerNet  # noqa: E402
from chakora.detection.train import predict  # noqa: E402
from chakora.eval.monte_carlo import Scene, run_point  # noqa: E402
from chakora.pose.guidance import ApproachGeometry  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
AHRS_SIGMA_DEG = (0.2, 0.2, 1.0)  # the attitude reference assumed in Phase 3a
CONDITIONS = ("day", "dusk", "night", "fog", "rain")
BANDS = [band_name(lo, hi) for lo, hi in DIST_BANDS_M]
BAND_CENTRES_M = [(lo + hi) / 2 for lo, hi in DIST_BANDS_M]

# Chart style, shared with results/phase3a. Categorical slots 1-5 for the five conditions
# (validated: CVD and normal-vision separation pass; sub-3:1 contrast is relieved by direct
# labels and by the tables in phase2.md, which carry every plotted number).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
REFERENCE = "#8a8a86"  # neutral, for the Monte Carlo prediction
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6b68", "#e4e4e0"


def load_model(run_dir: Path, device: torch.device) -> tuple[CornerNet, dict]:
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model = CornerNet(pretrained=False, width=ckpt["config"]["model"]["width"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt


def style_axis(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=30)
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xticks(range(len(BANDS)), BANDS)
    ax.set_xlabel("Distance to threshold", color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def line(ax, ys, color, label, dashed=False):
    xs = [i for i, y in enumerate(ys) if np.isfinite(y)]
    ys = [y for y in ys if np.isfinite(y)]
    if not xs:
        return
    ax.plot(xs, ys, color=color, linewidth=2, linestyle="--" if dashed else "-", marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
    ax._end_labels = [*getattr(ax, "_end_labels", []), (xs[-1], ys[-1], label)]


def place_end_labels(ax, min_gap_px: float = 13.0) -> None:
    """Direct labels beside each line's last point, in the text ink, pushed apart so they never overlap."""
    ax.figure.canvas.draw()
    items = sorted(((ax.transData.transform((x, y)), label) for x, y, label in getattr(ax, "_end_labels", [])),
                   key=lambda t: t[0][1])
    placed = []
    for (px, py), label in items:
        y = max(py, placed[-1] + min_gap_px) if placed else py
        placed.append(y)
        ax.annotate(label, ax.transData.inverted().transform((px, py)), xycoords="data",
                    xytext=(8, y - py), textcoords="offset points", va="center", fontsize=9, color=INK)


def plot_corner_error(table: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor=SURFACE)
    style_axis(ax, "Median corner error on the test split (runway visible)", "Median error (px, 1920x1080)")
    for cond, color in zip(CONDITIONS, SERIES, strict=True):
        if cond in table:
            line(ax, [table[cond][b].get("median_px", np.nan) for b in BANDS], color, cond)
    ax.set_xlim(-0.3, len(BANDS) - 0.7)
    # Five series: the legend names them (direct labels are for four or fewer); the table in
    # phase2.md carries every plotted value.
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=5, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_localizer(e2e: dict, mc: list[float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor=SURFACE)
    style_axis(ax, "End-to-end localizer error on the test split", "RMS localizer error (deg)")
    line(ax, [e2e["vision_only"][b]["rms_loc_err_deg"] for b in BANDS], SERIES[0], "detector, vision only")
    line(ax, [e2e["with_reference"][b]["rms_loc_err_deg"] for b in BANDS], SERIES[1], "detector + attitude ref")
    line(ax, mc, REFERENCE, "Monte Carlo at measured noise", dashed=True)
    # The label-corner floor is zero to rounding (see the table), so it is not drawn on a log axis.
    ax.set_xlim(-0.3, len(BANDS) + 0.9)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, labelcolor=INK)
    fig.tight_layout()
    place_end_labels(ax)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def failure_gallery(data: Path, frames: list[dict], pred: np.ndarray, truth: np.ndarray, errors: np.ndarray,
                    idx: np.ndarray, path: Path, cols: int = 4, tile_w: int = 320) -> None:
    """Crops around the worst frames: label outline in green, predicted corners as magenta crosses."""
    tiles = []
    for i in idx:
        f = frames[i]
        img = cv2.imread(str(data / f["image"]))
        pts = np.vstack([pred[i], truth[i]])
        x0, y0 = np.maximum(np.floor(pts.min(0) - 30), 0).astype(int)
        x1 = int(min(np.ceil(pts[:, 0].max() + 30), img.shape[1]))
        y1 = int(min(np.ceil(pts[:, 1].max() + 30), img.shape[0]))
        k = tile_w / max(x1 - x0, 1)
        crop = cv2.resize(img[y0:y1, x0:x1], (tile_w, max(1, round((y1 - y0) * k))), interpolation=cv2.INTER_NEAREST)
        crop = crop[: int(tile_w * 0.75)]
        crop = cv2.copyMakeBorder(crop, 0, int(tile_w * 0.75) - crop.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                                  value=(251, 252, 252))
        origin = np.array([x0, y0])
        truth_tile = np.round((truth[i] - origin) * k).astype(np.int32)
        pred_tile = np.round((pred[i] - origin) * k).astype(np.int32)
        cv2.polylines(crop, [truth_tile], True, (23, 138, 0), 1, cv2.LINE_AA)
        for x, y in pred_tile:
            cv2.drawMarker(crop, (int(x), int(y)), (172, 127, 238), cv2.MARKER_CROSS, 12, 2)
        caption = np.full((40, tile_w, 3), 252, dtype=np.uint8)
        cv2.putText(caption, f"{f['frame_id']}  {f['condition']}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (30, 31, 31), 1, cv2.LINE_AA)
        cv2.putText(caption, f"{f['dist_m'] / 1000:.1f} km   worst corner {errors[i].max():.1f} px",
                    (6, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (104, 107, 107), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(np.vstack([crop, caption]), 3, 3, 3, 3, cv2.BORDER_CONSTANT,
                                        value=(251, 252, 252)))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 252))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows))


def fmt(v, spec=".2f"):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, spec)


def write_report(out: Path, prefix: str, summary: dict) -> None:
    runs = summary["runs"]
    main = runs[0]
    lines = [
        "# Phase 2: runway corner detector",
        "",
        "Generated by `scripts/eval_corners.py`. Do not edit by hand.",
        "",
        f"- Test split: {summary['n_test_visible']} frames with the runway visible, "
        f"{summary['n_test_hidden']} with it hidden by fog or rain (farther than the visibility).",
        "- Errors are Euclidean, per corner, in full-resolution pixels (1920x1080), the units of `results/phase3a.md`.",
        "- The test split shares the runway, renderer and weather presets with training; it measures new "
        "poses, not new places.",
        "- Labels agree with the image edges to about 0.7 px RMS overall and 1.4 px under 1 km "
        "(`results/phase1.md`); errors near those values are limited by the labels.",
        "",
        "## Models on the test split",
        "",
        "| Model | Epoch | Median (px) | RMS (px) | 95th pct (px) | PCK@2px | PCK@5px | Detection rate | "
        "False detections (hidden runway) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        a = r["corners"]["all"]["all"]
        d = r["no_runway"]
        lines.append(f"| {r['name']} | {r['epoch']} | {fmt(a.get('median_px'))} | {fmt(a.get('rms_px'))} | "
                     f"{fmt(a.get('p95_px'))} | {fmt(a.get('pck@2px'), '.3f')} | {fmt(a.get('pck@5px'), '.3f')} | "
                     f"{fmt(d['detection_rate'], '.1%')} | {fmt(d['false_detection_rate'], '.1%')} |")
    lines += [
        "",
        "Detection rate and false detections use one threshold on the weakest corner's heatmap peak, set to keep "
        "95% of the visible validation frames.",
        "",
        f"## {main['name']}: median corner error by condition and distance (px)",
        "",
        "| Condition | " + " | ".join(BANDS) + " | All |",
        "|:---|" + "---:|" * (len(BANDS) + 1),
    ]
    for cond in ["all", *CONDITIONS]:
        if cond in main["corners"]:
            row = main["corners"][cond]
            lines.append(f"| {cond} | " + " | ".join(fmt(row[b].get("median_px")) for b in BANDS)
                         + f" | {fmt(row['all'].get('median_px'))} |")
    lines += [
        "",
        f"![Median corner error]({prefix}_corner_error.png)",
        "",
        f"## {main['name']}: end-to-end guidance error",
        "",
        "Predicted corners go through the same IPPE solver as the Phase 3a Monte Carlo. \"Monte Carlo\" is that "
        "simulation run at each band's centre with the corner noise measured here (on the nominal approach, so it "
        "is a guide, not an exact match for the varied test poses). \"Label corners\" solves from the labels, the "
        "floor set by geometry alone.",
        "",
        "| Distance | Corner RMS (px) | Localizer, vision only (deg) | Localizer, with reference (deg) | "
        "Localizer, Monte Carlo (deg) | Localizer, label corners (deg) | Lateral, vision only (m) | "
        "Glideslope, vision only (deg) | Failed |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    e2e = main["pose"]
    for b, mc in zip(BANDS, summary["monte_carlo_loc_deg"], strict=True):
        v, w, lab = e2e["vision_only"][b], e2e["with_reference"][b], summary["labels_pose"][b]
        lines.append(f"| {b} | {fmt(main['corners']['all'][b].get('rms_px'))} | {fmt(v['rms_loc_err_deg'], '.3f')} | "
                     f"{fmt(w['rms_loc_err_deg'], '.3f')} | {fmt(mc, '.3f')} | {fmt(lab['rms_loc_err_deg'], '.4f')} | "
                     f"{fmt(v['rms_lateral_err_m'])} | {fmt(v['rms_gs_err_deg'], '.3f')} | {v['failed']} of {v['n']} |")
    lines += [
        "",
        f"![Localizer error]({prefix}_localizer_error.png)",
        "",
        f"## {main['name']}: worst test frames",
        "",
        "Green: label outline. Magenta crosses: predicted corners.",
        "",
        f"![Worst frames]({prefix}_failures.png)",
        "",
        "| Frame | Condition | Distance (km) | Worst corner (px) | Confidence |",
        "|:---|:---|---:|---:|---:|",
    ]
    for w in main["worst"]:
        lines.append(f"| {w['frame_id']} | {w['condition']} | {w['dist_m'] / 1000:.2f} | {w['worst_px']:.1f} | "
                     f"{w['confidence']:.3f} |")
    (out / f"{prefix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="NAME=RUN_DIR; the first is the main model")
    ap.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "v1_train", help="exported training set")
    ap.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "v1", help="captured dataset (records)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--prefix", default="phase2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mc-trials", type=int, default=500)
    ap.add_argument("--max-batches", type=int, help="score only this many batches per set (quick checks)")
    args = ap.parse_args()

    device = torch.device(args.device)
    records = {r.frame_id: r for r in read_table(args.dataset)}
    runway = json.loads((args.dataset / "runway.json").read_text(encoding="utf-8"))
    corners_enu = np.asarray(runway["corners_enu"], dtype=np.float64)
    geom = ApproachGeometry.from_corners(corners_enu)

    sets = {
        "val": CornerDataset(args.data, "val"),
        "test": CornerDataset(args.data, "test"),
        "test_hidden": CornerDataset(args.data, "test", visible=False),
    }
    scale = sets["test"].scale
    loaders = {k: DataLoader(v, batch_size=8, num_workers=args.workers) for k, v in sets.items()}
    n_eval = {k: len(v) if args.max_batches is None else min(len(v), 8 * args.max_batches) for k, v in sets.items()}
    test_frames = sets["test"].frames[: n_eval["test"]]
    test_dist = np.array([f["dist_m"] for f in test_frames])

    # Geometry floor: the pose from the labels themselves.
    labels_pose = pose_table([pose_error(records[f["frame_id"]].corners_px, records[f["frame_id"]], corners_enu, geom)
                              for f in test_frames], test_dist)

    runs = []
    for spec in args.run:
        name, run_dir = spec.split("=", 1)
        model, ckpt = load_model(Path(run_dir), device)
        p = {k: predict(model, loader, device, max_batches=args.max_batches) for k, loader in loaders.items()}
        errors = corner_errors(p["test"]["pred"], p["test"]["truth"], scale)
        table = error_table(errors, test_dist, np.array(p["test"]["meta"]["condition"]))

        threshold = confidence_threshold(frame_confidence(p["val"]["peak"]))
        no_runway = detection_rates(frame_confidence(p["test"]["peak"]), frame_confidence(p["test_hidden"]["peak"]),
                                    threshold)

        pred_full = p["test"]["pred"] / scale
        sigma = float(np.sqrt(np.mean(errors**2)) / np.sqrt(2))  # per-coordinate noise for the solver weights
        rng = np.random.default_rng(0)
        pose = {
            "vision_only": pose_table([pose_error(c, records[f["frame_id"]], corners_enu, geom, sigma)
                                       for c, f in zip(pred_full, test_frames, strict=True)], test_dist),
            "with_reference": pose_table([pose_error(c, records[f["frame_id"]], corners_enu, geom, sigma,
                                                     AHRS_SIGMA_DEG, rng)
                                          for c, f in zip(pred_full, test_frames, strict=True)], test_dist),
        }
        conf = frame_confidence(p["test"]["peak"])
        worst = worst_frames(errors, 12)
        runs.append({
            "name": name, "run_dir": run_dir, "epoch": int(ckpt["epoch"]), "config": ckpt["config"],
            "corners": table, "no_runway": no_runway, "pose": pose,
            "worst": [{"frame_id": test_frames[i]["frame_id"], "condition": test_frames[i]["condition"],
                       "dist_m": float(test_frames[i]["dist_m"]), "worst_px": float(errors[i].max()),
                       "confidence": float(conf[i])} for i in worst],
            "_plot": (p["test"], errors, worst),
        })
        print(f"{name}: test median {table['all']['all'].get('median_px', float('nan')):.2f} px, "
              f"detection {no_runway['detection_rate']:.1%}, false detections {no_runway['false_detection_rate']:.1%}")

    # Monte Carlo at the main model's measured noise, on the nominal approach at each band's centre.
    main_run = runs[0]
    first = records[test_frames[0]["frame_id"]]
    scene = Scene(corners_enu=corners_enu, K=first.K, R_body_cam=first.R_body_cam,
                  cam_offset_body=first.cam_offset_body)
    mc = []
    for i, (b, centre) in enumerate(zip(BANDS, BAND_CENTRES_M, strict=True)):
        rms = main_run["corners"]["all"][b].get("rms_px")
        if rms is None:
            mc.append(float("nan"))
            continue
        res = run_point(scene, centre, rms / np.sqrt(2), args.mc_trials, np.random.default_rng([0, i]))
        mc.append(res.rms_loc_deg)

    args.out.mkdir(parents=True, exist_ok=True)
    test_pred, errors, worst = main_run["_plot"]
    plot_corner_error(main_run["corners"], args.out / f"{args.prefix}_corner_error.png")
    plot_localizer(main_run["pose"], mc, args.out / f"{args.prefix}_localizer_error.png")
    failure_gallery(args.data, test_frames, test_pred["pred"], test_pred["truth"], errors, worst,
                    args.out / f"{args.prefix}_failures.png")

    for r in runs:
        r.pop("_plot")
    summary = {"n_test_visible": len(test_frames), "n_test_hidden": n_eval["test_hidden"], "scale": scale,
               "attitude_reference_sigma_deg": AHRS_SIGMA_DEG, "monte_carlo_loc_deg": mc,
               "labels_pose": labels_pose, "runs": runs}
    (args.out / f"{args.prefix}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    write_report(args.out, args.prefix, summary)
    print(f"wrote {args.out / (args.prefix + '.md')}")


if __name__ == "__main__":
    main()
