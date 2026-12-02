"""Phase 2: export a captured dataset as a compact training set for the corner detector.

    python scripts/export_training_set.py --dataset data/v1 --out data/v1_train

Keeps frames with all four corners in view, halves them (1920x1080 -> 960x544 after padding)
and writes:

    <out>/images/<frame_id>.png
    <out>/labels.json    {"scale", "width", "height", "frames": [{frame_id, split, condition,
                          dist_m, visibility_m, runway_visible, image, corners_px}, ...]}

runway_visible is False when the frame is farther from the runway than the visibility: the
runway is labelled but hidden in fog or rain (see chakora.detection.export.runway_visible).

Every frame gets its split from configs/splits.yaml via its approach. Images already exported
are not written again, so the export can be re-run as the capture grows. Zip <out> to upload it.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from chakora.dataset.records import read_records
from chakora.dataset.splits import load_batches, split_by_approach
from chakora.detection.export import ExportedFrame, downscale_frame, padded_size, runway_visible

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=REPO_ROOT / "configs" / "splits.yaml")
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()

    lookup = split_by_approach(load_batches(args.splits))
    records = read_records(args.dataset)
    (args.out / "images").mkdir(parents=True, exist_ok=True)

    frames, skipped, written = [], 0, 0
    size = None
    for rec in records:
        if not rec.corners_visible.all():
            skipped += 1
            continue
        if rec.approach_id not in lookup:
            raise KeyError(f"{rec.frame_id}: approach {rec.approach_id!r} is not in {args.splits}")
        rel = f"images/{rec.frame_id}.png"
        dest = args.out / rel
        corners = rec.corners_px * args.scale
        if not dest.exists():
            img = cv2.imread(str(args.dataset / rec.image_path))
            if img is None:
                raise FileNotFoundError(args.dataset / rec.image_path)
            img, corners = downscale_frame(img, rec.corners_px, args.scale)
            cv2.imwrite(str(dest), img)
            written += 1
        if size is None:
            h, w = cv2.imread(str(dest)).shape[:2]
            size = (w, h)
        dist_m = float(np.hypot(rec.pos_enu[0], rec.pos_enu[1]))
        vis = float(rec.visibility_m) if np.isfinite(rec.visibility_m) else None
        frames.append(ExportedFrame(
            frame_id=rec.frame_id,
            split=lookup[rec.approach_id],
            condition=rec.condition,
            dist_m=dist_m,
            visibility_m=vis,
            runway_visible=runway_visible(dist_m, vis),
            image=rel,
            corners_px=np.round(corners, 4).tolist(),
        ))

    if size is None:
        raise SystemExit("no frames with all four corners in view")
    if size != padded_size(*size):
        raise SystemExit(f"exported size {size} does not divide by 32")
    labels = {"scale": args.scale, "width": size[0], "height": size[1], "frames": [asdict(f) for f in frames]}
    (args.out / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")

    counts: dict[str, int] = {}
    hidden: dict[str, int] = {}
    for f in frames:
        counts[f.split] = counts.get(f.split, 0) + 1
        if not f.runway_visible:
            hidden[f.condition] = hidden.get(f.condition, 0) + 1
    print(f"{len(frames)} frames ({written} newly written, {skipped} skipped: a corner out of view), "
          f"{size[0]}x{size[1]}, by split: {counts}")
    print(f"runway hidden by weather (beyond the visibility): {sum(hidden.values())} {hidden}")


if __name__ == "__main__":
    main()
