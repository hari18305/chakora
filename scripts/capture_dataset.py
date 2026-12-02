"""Phase 1: capture every placed-pose batch of a dataset from FlightGear.

Start FlightGear as described in scripts/capture_placed.py, then:

    python scripts/capture_dataset.py --dataset data/v1

Runs the batches in configs/splits.yaml one after another. It can be stopped at any time and
re-run; finished frames are skipped. The full v1 set is 26,000 frames, roughly 14 hours at
about 2 s per frame, and FlightGear stays fullscreen while it runs.

    --fraction 0.01    capture the first 1% of every batch (a quick look at every condition);
                       a later run with a larger fraction continues the same batches
    --conditions day fog    only these conditions
    --max-frames 1500  stop after this many new frames; exit code 3 means more remain

FlightGear slows to a crawl after an hour or so of capture. scripts/capture_v1.ps1 runs this
script in chunks and restarts FlightGear between them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from chakora.config import load_camera, load_runway
from chakora.dataset.records import build_table
from chakora.dataset.splits import load_batches
from chakora.sim.fg_capture import PlacedCapture, run_batch
from chakora.sim.fg_props import FGProps
from chakora.sim.window import restore_window

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="dataset directory, e.g. data/v1")
    ap.add_argument("--splits", type=Path, default=REPO_ROOT / "configs" / "splits.yaml")
    ap.add_argument("--fraction", type=float, default=1.0, help="capture this fraction of every batch")
    ap.add_argument("--conditions", nargs="*", default=None, help="only these conditions")
    ap.add_argument("--max-frames", type=int, default=None, help="stop after this many new frames")
    ap.add_argument("--port", type=int, default=5401)
    ap.add_argument("--no-fullscreen", action="store_true")
    args = ap.parse_args()
    if not 0.0 < args.fraction <= 1.0:
        ap.error("--fraction must be in (0, 1]")

    runway = load_runway(REPO_ROOT / "configs" / "runway_votv.yaml")
    cam = load_camera(REPO_ROOT / "configs" / "camera.yaml")
    batches = [b for b in load_batches(args.splits) if not args.conditions or b.condition in args.conditions]
    if not batches:
        ap.error("no batches match")

    totals = {"requested": 0, "saved": 0, "rejected": 0, "skipped": 0}
    finished = True
    with FGProps(port=args.port, timeout_s=30.0) as fg:
        restore_window()  # a minimized window renders black frames
        time.sleep(1.0)
        went_fullscreen = False
        if not args.no_fullscreen and not fg.get_bool("/sim/startup/fullscreen"):
            fg.run("toggle-fullscreen")
            time.sleep(3.0)
            went_fullscreen = True
        cap = PlacedCapture(fg, runway, cam, args.dataset)
        t0 = time.time()
        try:
            cap.setup()
            for batch in batches:
                limit = max(1, int(round(batch.n * args.fraction)))
                budget = None if args.max_frames is None else args.max_frames - totals["requested"]
                counts = run_batch(cap, batch.condition, batch.seed, batch.n, limit,
                                   log=lambda msg: print(msg, flush=True), max_new=budget)
                for key in totals:
                    totals[key] += counts[key]
                print(f"batch {batch.condition} seed {batch.seed} ({batch.split}): {counts}", flush=True)
                if not counts["complete"]:
                    finished = False
                    break
        finally:
            cap.close()
            if went_fullscreen:
                fg.run("toggle-fullscreen")

    elapsed = time.time() - t0
    build_table(args.dataset)
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    print(f"this run: {totals}")
    if totals["requested"]:
        print(f"{elapsed:.0f} s, {elapsed / totals['requested']:.2f} s per frame")
    print(f"dataset now has {manifest['n_frames']} frames: {manifest['by_condition']}")
    if not finished:
        print("stopped at --max-frames; more frames remain")
        sys.exit(3)


if __name__ == "__main__":
    main()
