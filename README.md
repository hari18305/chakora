# Chakora

> In Indian poetry, the chakora bird finds its way by moonlight alone.

Chakora is a GPS-denied, vision-only landing system for fixed-wing aircraft. It estimates the aircraft's pose relative to the runway from a forward camera, developed and tested in FlightGear at Trivandrum (VOTV).

## Status

Phase 0 (geometry core and FlightGear spike) and Phase 3a (pose from synthetic corners) are done; Phase 1 (data pipeline) is in progress.
The plan is in `docs/BUILD_PLAN.md`.

## Layout

```
configs/runway_votv.yaml   runway ends, heading, width, length (from FlightGear's apt.dat)
configs/camera.yaml        camera size, FOV and mount (frozen)
src/chakora/
  config.py                YAML config loaders
  types.py                 records passed between modules
  geometry/                frames.py, camera.py, runway.py
  sim/                     FlightGear property client
  detection/               runway detection (Phase 2)
  pose/                    IPPE pose, covariance, guidance (Phase 3)
  eval/                    Monte Carlo and reports
  fusion/                  state estimation (Phase 5)
  viz/                     drawing and plotting
scripts/                   runnable entry points
tests/
docs/                      module write-ups
```

## Setup

```bash
py -3.10 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest
```

## Run

```bash
.venv/Scripts/python scripts/project_runway.py
```

This projects the runway from 3 km out on a 3 degree path and draws it to `outputs/runway.png`.

With FlightGear running (see the launch command at the top of `scripts/fg_spike.py`):

```bash
.venv/Scripts/python scripts/fg_spike.py
.venv/Scripts/python scripts/measure_spike.py
```

The first places five poses, captures a frame for each and overlays the projected runway; the second measures the overlay against the rendered runway edges.
