"""Phase 1: capture one batch of labelled frames at sampled poses from FlightGear.

For the whole dataset use scripts/capture_dataset.py; this script is for a single batch.

Start FlightGear first, with the flight model off (run from PowerShell or cmd; Git Bash
rewrites the --prop:/... options into paths):

    fgfs.exe --aircraft=c172p --fdm=null --airport=VOTV --runway=14 --props=socket,bi,100,,5401,tcp
             --geometry=1920x1080 --fov=50 --timeofday=noon --enable-terrasync
             --disable-ai-traffic --disable-real-weather-fetch --disable-sound
             --prop:/sim/menubar/visibility=false --prop:/sim/model/c172p/enable-fog-frost=false

Then, for example:

    python scripts/capture_placed.py --dataset data/scratch --condition day --n 200 --seed 1

The window goes fullscreen for the capture (a 1920x1080 window loses the title bar's height)
and is restored afterwards. A capture can be stopped and re-run: frames already captured or
rejected are skipped.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from chakora.config import load_camera, load_runway
from chakora.dataset.records import build_table
from chakora.sim.fg_capture import CONDITIONS, PlacedCapture, run_batch
from chakora.sim.fg_props import FGProps
from chakora.sim.window import restore_window

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="dataset directory, e.g. data/scratch")
    ap.add_argument("--condition", choices=sorted(CONDITIONS), default="day")
    ap.add_argument("--n", type=int, required=True, help="number of poses in the batch")
    ap.add_argument("--seed", type=int, required=True, help="pose sampler seed; also the split unit")
    ap.add_argument("--limit", type=int, default=None, help="capture only the first LIMIT poses of the batch")
    ap.add_argument("--port", type=int, default=5401)
    ap.add_argument("--no-fullscreen", action="store_true", help="leave the window as it is")
    args = ap.parse_args()

    runway = load_runway(REPO_ROOT / "configs" / "runway_votv.yaml")
    cam = load_camera(REPO_ROOT / "configs" / "camera.yaml")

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
            counts = run_batch(cap, args.condition, args.seed, args.n, args.limit,
                               log=lambda msg: print(msg, flush=True))
        finally:
            cap.close()
            if went_fullscreen:
                fg.run("toggle-fullscreen")

    elapsed = time.time() - t0
    build_table(args.dataset)
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    counts.pop("complete")
    print(f"requested {counts['requested']}, saved {counts['saved']}, rejected {counts['rejected']} "
          f"(runway not in view), skipped {counts['skipped']} already done")
    if counts["requested"]:
        print(f"{elapsed:.0f} s, {elapsed / counts['requested']:.2f} s per frame")
    print(f"dataset now has {manifest['n_frames']} frames: {manifest['by_condition']}")


if __name__ == "__main__":
    main()
