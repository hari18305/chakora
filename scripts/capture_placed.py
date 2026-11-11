"""Phase 1: capture labelled frames at sampled poses from FlightGear.

Start FlightGear first, with the flight model off (run from PowerShell or cmd; Git Bash
rewrites the --prop:/... options into paths):

    fgfs.exe --aircraft=c172p --fdm=null --airport=VOTV --runway=14 --props=socket,bi,100,,5401,tcp
             --geometry=1920x1080 --fov=50 --timeofday=noon --enable-terrasync
             --disable-ai-traffic --disable-real-weather-fetch --disable-sound
             --prop:/sim/menubar/visibility=false --prop:/sim/model/c172p/enable-fog-frost=false

Then, for example:

    python scripts/capture_placed.py --dataset data/v1 --condition day --n 8000 --seed 1

The window goes fullscreen for the capture (a 1920x1080 window loses the title bar's height)
and is restored afterwards. A capture can be stopped and re-run: frames whose record exists
are skipped. Frames are named <condition>-<seed>-<index>, and the pose sampler seed is the
unit that train/test splits are made on.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from chakora.config import load_camera, load_runway
from chakora.dataset.records import build_table
from chakora.dataset.sampler import sample_poses
from chakora.sim.fg_capture import CONDITIONS, PlacedCapture
from chakora.sim.fg_props import FGProps

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="dataset directory, e.g. data/v1")
    ap.add_argument("--condition", choices=sorted(CONDITIONS), default="day")
    ap.add_argument("--n", type=int, required=True, help="number of poses to sample")
    ap.add_argument("--seed", type=int, required=True, help="pose sampler seed; also the split unit")
    ap.add_argument("--port", type=int, default=5401)
    ap.add_argument("--no-fullscreen", action="store_true", help="leave the window as it is")
    args = ap.parse_args()

    runway = load_runway(REPO_ROOT / "configs" / "runway_votv.yaml")
    cam = load_camera(REPO_ROOT / "configs" / "camera.yaml")
    samples = sample_poses(args.n, args.seed)
    approach_id = f"placed-{args.condition}-{args.seed:04d}"
    spec = CONDITIONS[args.condition]
    # Visibility varies within a batch for fog and rain: one value per block of frames, seeded.
    vis_rng = np.random.default_rng([args.seed, 99])
    block = 50

    with FGProps(port=args.port, timeout_s=30.0) as fg:
        went_fullscreen = False
        if not args.no_fullscreen and not fg.get_bool("/sim/startup/fullscreen"):
            fg.run("toggle-fullscreen")
            time.sleep(3.0)
            went_fullscreen = True
        cap = PlacedCapture(fg, runway, cam, args.dataset)
        t0 = time.time()
        skipped = 0
        condition_set = False
        try:
            cap.setup()
            for i, sample in enumerate(samples):
                frame_id = f"{args.condition}-{args.seed:04d}-{i:05d}"
                if i % block == 0:
                    vis = float(vis_rng.uniform(*spec.visibility_m))
                    if not all(cap.is_done(f"{args.condition}-{args.seed:04d}-{j:05d}")
                               for j in range(i, min(i + block, len(samples)))):
                        if not condition_set:
                            cap.set_condition(args.condition, vis)
                            condition_set = True
                        elif spec.visibility_m[0] != spec.visibility_m[1]:
                            cap.set_visibility(vis)
                        print(f"[{i}/{len(samples)}] {args.condition}: sun {cap.sun_elev_deg:.1f} deg, "
                              f"visibility {cap.visibility_m:.0f} m, {time.time() - t0:.0f} s elapsed", flush=True)
                if cap.is_done(frame_id):
                    skipped += 1
                    continue
                cap.capture(frame_id, approach_id, sample)
        finally:
            cap.close()
            if went_fullscreen:
                fg.run("toggle-fullscreen")

    elapsed = time.time() - t0
    build_table(args.dataset)
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    print(f"requested {cap.requested}, saved {cap.saved}, rejected {len(cap.rejected)} (runway not in view), "
          f"skipped {skipped} already done")
    if cap.requested:
        print(f"{elapsed:.0f} s, {elapsed / cap.requested:.2f} s per frame")
    print(f"dataset now has {manifest['n_frames']} frames: {manifest['by_condition']}")


if __name__ == "__main__":
    main()
