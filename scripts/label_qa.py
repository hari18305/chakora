"""Phase 1 label QA: compare labels with the runway edges found in the images.

Takes a seeded random sample of daylight frames from a dataset, finds the asphalt-to-grass
edges near the labelled runway sides, and reports the offset of the labels from them.

    python scripts/label_qa.py --dataset data/v1 --n 50

Writes <dataset>/label_qa.json and prints a summary. The headline number is the RMS of the
side-edge offsets at the four corners; the far-end offset is listed separately because the
far end is smeared at a grazing angle and reads short (see docs/geometry.md section 5).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from chakora.dataset.records import read_records
from chakora.eval.edge_qa import measure_edges, side_offsets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Daylight, clear air, whole runway in view: the only frames this check can measure.
    records = [r for r in read_records(args.dataset) if r.condition == "day" and r.corners_visible.all()]
    if not records:
        raise SystemExit("no day frames with all four corners visible")
    rng = np.random.default_rng(args.seed)
    chosen = [records[i] for i in sorted(rng.choice(len(records), size=min(args.n, len(records)), replace=False))]

    results, offsets, far_ends = [], [], []
    bands = {"under 1 km": (0.0, 1000.0), "1-4 km": (1000.0, 4000.0), "over 4 km": (4000.0, 1e9)}
    by_band: dict[str, list[float]] = {name: [] for name in bands}
    for rec in chosen:
        img = cv2.imread(str(args.dataset / rec.image_path))
        res = measure_edges(img, rec.corners_px)
        dist = float(np.hypot(rec.pos_enu[0], rec.pos_enu[1]))
        results.append({"frame_id": rec.frame_id, "dist_m": dist, **res})
        offsets += side_offsets(res)
        for name, (lo, hi) in bands.items():
            if lo <= dist < hi:
                by_band[name] += side_offsets(res)
        if res["far_end_px"] is not None:
            far_ends.append(res["far_end_px"])

    offsets = np.array(offsets)
    measured = sum(1 for r in results if r["left"] or r["right"])
    summary = {
        "frames_sampled": len(chosen),
        "frames_measured": measured,
        "side_offsets": int(len(offsets)),
        "side_rms_px": float(np.sqrt(np.mean(offsets**2))) if len(offsets) else None,
        "side_mean_px": float(offsets.mean()) if len(offsets) else None,
        "side_max_abs_px": float(np.abs(offsets).max()) if len(offsets) else None,
        "far_end_median_px": float(np.median(far_ends)) if far_ends else None,
        "far_end_measured": len(far_ends),
        "side_rms_px_by_distance": {
            name: (float(np.sqrt(np.mean(np.square(v)))) if v else None) for name, v in by_band.items()
        },
    }
    (args.dataset / "label_qa.json").write_text(
        json.dumps({"summary": summary, "frames": results}, indent=2), encoding="utf-8"
    )

    print(f"{'frame':<18} {'dist m':>7} {'L near':>6} {'L far':>6} {'R near':>6} {'R far':>6} {'far end':>7}")
    for r in results:
        vals = [r["left"] and r["left"]["near_px"], r["left"] and r["left"]["far_px"],
                r["right"] and r["right"]["near_px"], r["right"] and r["right"]["far_px"], r["far_end_px"]]
        cells = " ".join("   n/a" if v is None else f"{v:+6.2f}" for v in vals)
        print(f"{r['frame_id']:<18} {r['dist_m']:7.0f} {cells}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
