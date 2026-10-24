# Chakora

> In Indian poetry, the chakora bird finds its way by moonlight alone.

Chakora is a GPS-denied, vision-only landing system for fixed-wing aircraft. It estimates the aircraft's pose relative to the runway from a forward camera, developed and tested in FlightGear at Trivandrum (VOTV).

## Status

Phase 0: runway geometry and camera projection.

## Layout

```
configs/runway_votv.yaml   runway ends, heading, width, length (from OurAirports)
src/chakora/
  config.py                YAML config loader
  geometry/                frames.py, camera.py, runway.py
  sim/                     FlightGear I/O
  detection/               runway detection (Phase 2)
  pose/                    PnP pose estimation (Phase 3)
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

This loads the runway config and draws a quadrilateral to `outputs/runway.png`. Until the projection is implemented, the four corner pixels are placeholders.
