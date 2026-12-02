# Chakora

> In Indian poetry, the chakora bird finds its way by moonlight alone.

Chakora is a GPS-denied, vision-only landing system for fixed-wing aircraft. It estimates the aircraft's pose relative to the runway from a forward camera, developed and tested in FlightGear at Trivandrum (VOTV).

## Status

- Phase 0 (geometry core and FlightGear spike): done.
- Phase 3a (pose from synthetic corners): done. Results in `results/phase3a.md`.
- Phase 1 (data pipeline): in progress. Placed-pose capture, auto-labelling, splits and label QA
  work; 260 of the 26,000 planned frames are captured. Results in `results/phase1.md`.
- Phase 2 (runway corner detector) and later: not started.

The plan is in `docs/BUILD_PLAN.md`.

## Layout

```
configs/runway_votv.yaml   runway ends, heading, width, length (from FlightGear's apt.dat)
configs/camera.yaml        camera size, FOV and mount (frozen)
configs/splits.yaml        dataset v1 capture batches and their train/val/test split
src/chakora/
  config.py                YAML config loaders
  types.py                 records passed between modules
  geometry/                frames.py, camera.py, runway.py
  sim/                     FlightGear property client, placed and flown capture
  dataset/                 pose sampler, auto-labels, frame records, splits
  detection/               runway detection (Phase 2)
  pose/                    IPPE pose, covariance, attitude-aided pose, guidance (Phase 3)
  control/                 approach controller for flown capture
  eval/                    Monte Carlo, label QA and reports
  fusion/                  state estimation (Phase 5)
  viz/                     drawing and plotting
scripts/                   runnable entry points
tests/
docs/                      module write-ups
results/                   generated reports (do not edit by hand)
```

## Setup

Python 3.10 or later.

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Windows (PowerShell):

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

CI runs `ruff check .` and `pytest` on Ubuntu (`.github/workflows/ci.yml`).

## Run

These need no simulator and run on any OS (with the virtual environment active):

```bash
python scripts/project_runway.py         # draws the runway from 3 km out to outputs/runway.png
python scripts/run_pose_monte_carlo.py   # regenerates results/phase3a.*
```

### With FlightGear

Capture drives a running FlightGear through its property server. The launch commands are at the
top of each script. Capture has been run on Windows only: keeping the FlightGear window in front
(`src/chakora/sim/window.py`) and `scripts/capture_v1.ps1` are Windows-specific.

```bash
python scripts/fg_spike.py                          # Phase 0: five placed poses with overlays
python scripts/measure_spike.py                     # measures the overlays against the rendered edges
python scripts/capture_dataset.py --dataset data/v1 --fraction 0.01   # Phase 1: placed-pose capture
python scripts/capture_flown.py --dataset data/v1 --approach 1        # Phase 1: one flown approach
```

Captured data goes to `data/`, which is not in the repository. To rebuild the Phase 1 report from it:

```bash
python scripts/label_qa.py --dataset data/v1 --n 50
python scripts/report_phase1.py --dataset data/v1
```
