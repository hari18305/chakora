# Chakora

> In Indian poetry, the chakora bird finds its way by moonlight alone.

Chakora is a GPS-denied, vision-only landing system for fixed-wing aircraft. It estimates the aircraft's pose relative to the runway from a forward camera, developed and tested in FlightGear at Trivandrum (VOTV).

## Status

- Phase 0 (geometry core and FlightGear spike): done.
- Phase 3a (pose from synthetic corners): done. Results in `results/phase3a.md`.
- Phase 1 (data pipeline): in progress. Placed-pose capture, auto-labelling, splits and label QA
  work; 3,900 of the 26,000 planned frames are captured, and no flown approaches yet. Label error
  is 0.73 px RMS overall but 1.43 px under 1 km. Results in `results/phase1.md`.
- Phase 2 (runway corner detector): in progress. First models trained and evaluated (below).
  Uncertainty calibration and sub-pixel refinement are not done.
- Phase 8 (real-time): first pass only. ONNX export, INT8 and CPU latency; no GPU timing or TensorRT.
- Phases 3b, 4 to 7 and 9 (end-to-end pipeline, night lights, fusion, HUD, closed loop): not started.

## Corner detector results

A ResNet-18 with a small decoder predicts four heatmaps; a soft-argmax turns them into sub-pixel
corners. Trained on 2,779 simulator frames for 30 epochs, scored on 345 test frames in which the
runway is visible. Errors are per corner, in pixels of the 1920x1080 frame.

| Backbone start | Median | RMS | 95th pct | Within 2 px | Within 5 px |
|:---|---:|---:|---:|---:|---:|
| ImageNet | 0.86 | 2.26 | 3.65 | 88.2% | 96.5% |
| From scratch | 1.70 | 24.44 | 9.38 | 58.6% | 89.1% |

With the ImageNet-started model:

- **Guidance:** corners passed through the planar PnP solver give an RMS localizer error of 0.017
  degrees at 0-1 km, rising to 0.099 degrees at 4-8 km.
- **Runway hidden by fog or rain:** at a confidence threshold set on validation, 92.5% of visible
  test frames are accepted and 0 of 45 hidden ones.
- **ONNX:** corners match PyTorch to within 0.024 px on all 345 frames.
- **Latency:** 280 ms per frame on a laptop CPU (i5-12500H), against a 33 ms budget. INT8 makes the
  file 4x smaller and the network 11% faster, and raises the median error to 0.93 px.

Full tables and the worst frames are in `results/phase2.md` and `results/phase8.md`.

Limits: the imagery is simulated, from one airport and one renderer, so the test split measures
new poses, not new places. Errors are heavy-tailed (RMS is well above the median). Fog has only 16
visible test frames. Each model was trained once, with one seed.

The plan is in `docs/BUILD_PLAN.md`.

## Layout

```
configs/runway_votv.yaml   runway ends, heading, width, length (from FlightGear's apt.dat)
configs/camera.yaml        camera size, FOV and mount (frozen)
configs/splits.yaml        dataset v1 capture batches and their train/val/test split
configs/train_corners.yaml corner detector training settings
src/chakora/
  config.py                YAML config loaders
  types.py                 records passed between modules
  geometry/                frames.py, camera.py, runway.py
  sim/                     FlightGear property client, placed and flown capture
  dataset/                 pose sampler, auto-labels, frame records, splits
  detection/               corner detector: export, augmentation, model, training, evaluation, ONNX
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

### Corner detector

These need PyTorch (`pip install -e ".[dev,train]"`) and a captured dataset in `data/v1`. The models
here were trained on a Colab GPU.

```bash
python scripts/export_training_set.py --dataset data/v1 --out data/v1_train
python scripts/train_corners.py --data data/v1_train --out runs/corners_r18
python scripts/train_corners.py --data data/v1_train --out runs/corners_r18_scratch --no-pretrained
python scripts/eval_corners.py --run pretrained=runs/corners_r18 --run scratch=runs/corners_r18_scratch
python scripts/bench_detector.py --run runs/corners_r18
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
