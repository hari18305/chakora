# CLAUDE.md

Guidance for Claude Code in this repository: what the project is, how to work in it, and the
development plan from the first commit to the final demo, with where each phase stands.

The design reasoning (why IPPE, why angular guidance, the error budget, the risks) is in
`docs/BUILD_PLAN.md`. This file is the plan you work from. If the two disagree, the code and
the generated `results/` are what is true; fix whichever document is wrong.

---

## 1. The project in one paragraph

Chakora is a GPS-denied, vision-only landing system for a fixed-wing aircraft, developed in
FlightGear 2024.1 at Trivandrum (VOTV), runway 14, flown by the c172p. A forward camera finds the
runway (by day, its four corners; by night, its lights). The runway's known geometry gives the
aircraft's pose (IPPE planar PnP), an error-state Kalman filter with a simulated IMU carries it
through dropouts and judges its own integrity, and the result drives an ILS-style HUD and, at the
end, a closed-loop autopilot that lands the aircraft.

**Final demo:** a 2–3 minute night approach to VOTV 14 with GPS off, showing the HUD, the
estimated vs true path, and touchdown on the centreline.

**Milestone (end of Phase 3b):** a complete, showable project (README, 30 s clip, results
tables) built from detector → pose → guidance on real rendered frames. Applications start then.

---

## 2. Working rules

### Commands

```powershell
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # add ",train" for torch, torchvision, onnx (Phase 2 and 8 only)
ruff check .
pytest
```

CI (`.github/workflows/ci.yml`) runs `ruff check .` and `pytest` on Ubuntu, Python 3.10, without
the `train` extra and without FlightGear. So:

- Tests must not need FlightGear, a GPU, `data/` or `runs/`. Tests that need torch must skip
  cleanly when it is not installed (`pytest.importorskip("torch")`).
- Windows-only code (`sim/window.py`, `scripts/capture_v1.ps1`) must import safely on Linux.
- Run `ruff check .` and `pytest` before calling any change done.

### Conventions (do not break these)

- **Frames:** world is ENU, origin at the runway-14 *landing threshold* (displaced 406 m from the
  pavement end), metres, MSL heights. Body is x forward, y right, z down. `R_enu_body` takes body
  vectors to ENU. Headings are true, not magnetic.
- **Pixels:** (u, v), u right, v down, from the top-left; continuous coordinates with pixel
  centres at +0.5. OpenCV index coordinates differ by 0.5; convert explicitly.
- **Corner order everywhere:** near-left, near-right, far-right, far-left, as seen on final.
  Never augment with a horizontal flip.
- **Errors are reported in full-resolution pixels** (1920×1080), so detector error reads straight
  off the Phase 3a curves.
- **Modules talk only through `src/chakora/types.py`** (`FrameRecord`, `CornerDetection`,
  `LightDetections`, `PoseEstimate`, `NavState`, `Guidance`). Swapping synthetic corners for the
  detector, or IPPE for another solver, must change nothing downstream.
- **`configs/camera.yaml` is frozen** (2026-11-11). Changing it invalidates every dataset.
- **Runway geometry comes from FlightGear's `apt.dat`**, not OurAirports, because labels must match
  what the renderer draws. Labels follow the visible asphalt edge (`asphalt_margin_m`).
- **Splits are by pose-sampler seed and approach, never by frame.** Seeds 1xx train, 2xx val,
  3xx test. The test split is never trained on and never used to choose thresholds (use val).
- **Every random process is seeded.** Scripts are config-driven (`configs/*.yaml`, CLI overrides).
- **`results/` is generated.** Never edit a results file by hand; change the script that writes
  it and rerun. Raw data (`data/`), runs (`runs/`) and scratch (`outputs/`) stay out of git.
- **Docs:** a module is not finished until `docs/` explains it (see `docs/README.md`). The owner
  rewrites drafts in their own words; Claude may draft, and must say it drafted.
- **Style:** plain, precise English with British spellings (centreline, metres) in docs,
  docstrings and commit messages. Docstrings explain *why* and state units and frames. Commit
  messages are short imperative sentences ("Add the ...", "Fix the ...").
- **Branches:** one branch per phase or piece (`phase2-corner-detector`), PR into `main`.

### Where things are

```
configs/      camera (frozen), runway_votv, splits, train_corners; later sim, filter
src/chakora/  geometry/ sim/ dataset/ detection/ pose/ fusion/ control/ eval/ viz/  (+ hud/ later)
scripts/      one entry point per job; FlightGear launch commands are at the top of each
tests/        one test file per module
docs/         BUILD_PLAN.md, geometry.md, later one write-up per module
results/      generated reports per phase (committed)
data/         v1 (captured), v1_train (exported), colab (upload bundle) - not in git
```

FlightGear capture runs on Windows only: FlightGear fullscreen on the grabbed monitor, property
server on `--props=socket,bi,100,,5401,tcp`, `--fdm=null` for placed capture. Training runs on
Colab (`data/colab/COLAB_STEPS.md`, `train_corners_colab.ipynb`) or a rented GPU.

---

## 3. Status at a glance (2026-12-02)

| Phase | What | State |
|---|---|---|
| 0 | Geometry core, FlightGear spike | Done (2026-11-11) |
| 3a | Pose from synthetic corners | Done (2026-11-11), plus attitude-aided pose |
| 1 | Data pipeline | In progress: 3,900 of 26,000 placed frames; no flown approaches yet |
| 2 | Runway corner detector | In progress: model, training loop and evaluation written; first trained model pending |
| 3b | Detector + pose integration → **milestone** | Not started |
| 4 | Night / low-visibility (lights) | Not started |
| 5 | Visual-inertial fusion and integrity | Not started |
| 6 | Pilot HUD | Not started |
| 7 | Closed-loop landing | Not started (approach controller exists for flown capture) |
| 8 | Real-time pipeline (ONNX, TensorRT, CUDA) | Not started |
| 9 | Packaging and write-up | Not started |

Update this table and the checkboxes below whenever a phase moves. Keep the README's Status
section in step with it.

---

## 4. Development plan, phase by phase

Each phase lists what to build, the files it lives in, and exit criteria. A phase is done only
when every exit box is ticked from a number in a generated `results/` file.

### Phase 0 — Geometry core and FlightGear spike ✅

**Built:** `geometry/frames.py` (geodetic→ENU, body and camera rotations), `geometry/camera.py`
(K from FOV, projection with in-front mask, camera pose from aircraft state and mount),
`geometry/runway.py` (corners in ENU from config), `sim/fg_props.py` (property-server client),
`scripts/project_runway.py`, `scripts/fg_spike.py`, `scripts/measure_spike.py`,
`docs/geometry.md`.

- [x] Overlay on 5 placed FlightGear frames, corner error ≤ 2 px each.
- [x] `docs/geometry.md` covers frames, K, projection chain, mount, threshold choice.
- [x] `configs/camera.yaml` frozen: 1920×1080, 50° HFOV (fx ≈ 2059 px), −3° tilt, zero offset.
- [x] Gate passed: FlightGear gives frames of known FOV paired with exact state; the JSBSim +
  own-renderer fallback is not needed.

### Phase 3a — Pose from synthetic corners ✅

**Built:** `pose/ippe.py` (IPPE, candidate choice by plausibility then reprojection error,
refinement), `pose/covariance.py` (6×6 from the reprojection Jacobian), `pose/aided.py`
(attitude prior), `pose/guidance.py` (localizer/glideslope degrees, lateral/vertical metres,
distance, height), `eval/monte_carlo.py`, `scripts/run_pose_monte_carlo.py` →
`results/phase3a.*`.

- [x] Zero-noise pose matches truth to numerical precision.
- [x] Error vs distance for σ = 0.5, 1, 2, 4 px, against the small-angle budget.
- [x] Predicted covariance within 20% of Monte Carlo spread.
- [x] Lateral error explained: roll is weakly observed from four corners; an attitude reference
  recovers about half; the rest needs the filter to carry yaw (Phase 5).
- [ ] Ambiguity analysis written up: where IPPE picks the wrong candidate and how often.
  (Fold into Phase 3b's report if not done sooner.)

**Pending change (uncommitted):** IPPE now runs on corners projected onto their best-fit plane,
because real VOTV corners sit ±3.7 cm off-plane and OpenCV returns no IPPE solution for
non-coplanar points; refinement still fits the true 3D corners. Commit with its test.

### Phase 1 — Data pipeline (in progress)

**Built:** `sim/fg_capture.py` (placed capture: freeze, set pose/time/weather, settle,
screenshot, read back, label from read-back state), `dataset/sampler.py` (corridor 8 km→200 m,
lateral ±150 m widening with distance, ±1.5° vertical, roll ±10°, crab ±10°, stratified by
distance), `dataset/labels.py` (corners, visibility, filled mask), `dataset/records.py`
(`FrameRecord` Parquet), `dataset/splits.py` + `configs/splits.yaml`, `eval/edge_qa.py` +
`scripts/label_qa.py`, `sim/fg_flown.py` + `sim/screen.py` + `control/approach.py` (flown
capture), `eval/phase1_report.py` + `scripts/report_phase1.py`, `scripts/capture_v1.ps1`.

**Remaining work, in order:**

1. **Finish placed capture of dataset v1** with `scripts/capture_v1.ps1` in chunks: day 8,000,
   dusk 4,000, night 8,000, fog 4,000, rain 2,000 (80/10/10 by seed). Rerun
   `scripts/report_phase1.py` after each session. Capture is resumable per batch; never reseed a
   batch that already has frames.
2. **Look into label error under 1 km** (1.43 px RMS vs the 1 px target; overall 0.73 px). Likely
   causes to check: grazing-angle smear at the far end, asphalt margin, edge-fit window size at
   large image scale. Either fix the label or document why the QA measure overstates it.
3. **Add no-runway frames** (looking away, runway out of frame, fog that hides it) to measure
   false detections in Phase 2. Today every saved frame has all four corners in view.
4. **Flown capture:** fly ≥ 3 scripted approaches per condition with `scripts/capture_flown.py`
   (target: day 10, dusk 5, night 10, fog 5, rain 3), state at ~50 Hz, frames at ~10 Hz, both
   stamped with `/sim/time/elapsed-sec`. Verify overlays on 3 approaches.
5. **Sync audit** in `results/phase1.md`: frames requested vs saved, and `state_image_dt_s` max and
   99th percentile for flown capture.
6. **LARD import** into the `FrameRecord` schema as a cross-renderer held-out set. Low priority;
   may slip until after the milestone.
7. One extra held-out set from an unseen time of year (sun angle), if time allows.

**Exit criteria**
- [ ] Label reprojection RMS ≤ 1 px on the QA set, in every distance band or explained.
- [x] Splits fixed and documented (`configs/splits.yaml`).
- [ ] Dataset v1 complete, with manifest (counts, conditions, hash) and distance histogram in
  `results/phase1.md`.
- [ ] Flown approaches replay with image and state in sync (overlay check on 3 approaches).
- [ ] Sync audit in `results/phase1.md`.

### Phase 2 — Runway corner detector (in progress)

**Design (differs from BUILD_PLAN's YOLO baseline):** ResNet-18 backbone (ImageNet weights) →
light top-down decoder back to stride 4 → four heatmaps → spatial softmax + soft-argmax for
differentiable, sub-pixel corners. Input is the frame halved by area averaging (960 px wide,
bottom-padded to a multiple of 32). Chosen because a runway 4 km out is ~12 px wide at that
input, and a stride-4 argmax would quantise to 4 px.

**Built:** `detection/export.py` + `scripts/export_training_set.py`, `detection/dataset.py`,
`detection/augment.py` (affine + photometric, no flip), `detection/model.py`,
`detection/metrics.py`, `detection/train.py` + `scripts/train_corners.py` +
`configs/train_corners.yaml`, and (uncommitted) `detection/evaluate.py` +
`scripts/eval_corners.py` + tests.

**Remaining work, in order:**

1. Commit the evaluation module with its tests.
2. **First training run** on the 3,900-frame export (Colab). Record the run directory, config
   and commit in the report. Expect it to underfit far frames; that is the baseline.
3. **Evaluate on test** with `scripts/eval_corners.py` → `results/phase2.md`: corner error by
   distance band (per 1 km to 8 km) and condition; detection rate; the pose and guidance error the
   predicted corners produce through IPPE, set against the Monte Carlo for the measured noise.
4. **Per-corner uncertainty:** calibrate heatmap spread/peak against measured error on **val**,
   write it to `CornerDetection.sigma_px`, and check calibration on test.
5. **No-runway handling:** threshold on heatmap peak chosen on val; report false detections on
   test.
6. **Sub-pixel edge refinement:** around each predicted corner, fit the runway edge and threshold
   lines (gradients in a local window), intersect them, keep only good fits. Report the gain by
   distance; expect it mainly beyond 3 km.
7. Retrain on the full v1 once capture finishes. If far-range detection drops early: higher input
   resolution, or a second pass on a crop around the predicted runway (later, the filter prior).
8. Cross-renderer result on LARD, even if poor.

**Exit criteria (test split; adjust targets after the first run, and say so)**
- [ ] Detection rate ≥ 95% within 4 km in day, per 1 km bin to 8 km, per condition.
- [ ] Median corner error ≤ 2 px within 4 km in day; refinement shows a measurable gain far out.
- [ ] False detection rate on no-runway frames reported.
- [ ] `sigma_px` calibrated (predicted vs measured error) and reported.
- [ ] LARD result reported.
- [ ] `docs/detection.md` written.

### Phase 3b — Integrate detector with pose → MILESTONE

**Build**
- `pose/pipeline.py` (or similar): image → detector → refinement → IPPE (or aided pose when an
  attitude is available) → guidance, emitting `CornerDetection`, `PoseEstimate`, `Guidance`.
- Gating: reject when reprojection RMS, corner confidence or `sigma_px` is out of bounds;
  thresholds in config, chosen on val.
- IPPE ambiguity: log the rejected candidate's margin; report wrong-candidate rate by distance.
- Evaluation on test placed frames and flown test approaches: lateral, vertical, range,
  localizer and glideslope error vs distance, by condition.
- Basic HUD (`hud/overlay.py`): projected runway outline from the *estimated* pose, deviation
  bars, distance to threshold.
- README: architecture diagram, results tables pulled from `results/`, a 30 s clip.

**Exit criteria**
- [ ] `results/phase3.md`: end-to-end error vs distance next to the synthetic Monte Carlo curve for
  the measured corner noise.
- [ ] Guidance deviations in degrees; compare to ILS only where the numbers support it.
- [ ] Ambiguity analysis (carried over from 3a).
- [ ] `docs/pose.md` written.
- [ ] **Milestone: README, clip, results. Start applying.**

### Phase 4 — Night and low-visibility mode

**Build**
- `geometry/lights.py`: 3D light model for VOTV 14 from `apt.dat` lighting codes: edge lights,
  threshold and end lights, approach lighting system, PAPI. Check spacing against what FlightGear
  renders (ALS on); if some lights are not drawn, model only what is visible.
- `detection/lights.py`: adaptive threshold + connected components, sub-pixel centroids, reject by
  size and shape → `LightDetections`.
- `pose/lights.py`: predict light positions from a prior pose (filter, or coarse search when
  cold), nearest-neighbour association, RANSAC over pose hypotheses, PnP on all inliers.
- Mode selector: surface vs light mode from image brightness and each mode's quality metrics,
  with hysteresis so it does not chatter.
- Optional: synthetic IR rendering.

**Exit criteria**
- [ ] Night pose error vs distance, beside day surface mode (`results/phase4.md`).
- [ ] Detection range in fog for each mode.
- [ ] A dusk-to-night flown approach switching modes without pose jumps.
- [ ] `docs/lights.md` written.

### Phase 5 — Visual-inertial fusion and integrity

**Build**
- `configs/filter.yaml`: IMU grades (tactical to consumer), noise, gating and alert limits.
- `fusion/imu_sim.py`: 100 Hz accelerometer and gyro from flown truth, white noise, bias random
  walk, turn-on bias; seeded.
- `fusion/eskf.py`: error-state EKF, 15 error states (position, velocity, attitude, accel bias,
  gyro bias). Propagate at 100 Hz; update from vision `PoseEstimate` (10 Hz, with its covariance),
  baro altitude, and radar altimeter below 2,500 ft. Output `NavState`.
- Latency: vision stamped at exposure time, applied by re-propagating from a short state buffer.
- Gating: NIS chi-squared per update; log every rejection.
- Integrity: horizontal and vertical protection levels from covariance; alert limits per height
  band; `go_around` when exceeded below decision height.
- Fault injection: fog bank at 2 km, glare, wrong runway (parallel taxiway), 5/10/20 s vision
  blackout, biased IMU.
- Feed the filter's attitude into `pose/aided.py` to close the lateral gap from Phase 3a.

**Exit criteria (`results/phase5.md`)**
- [ ] Position error with vs without fusion on flown test approaches.
- [ ] Drift during 5/10/20 s blackouts.
- [ ] NEES/NIS within chi-squared bounds over test approaches.
- [ ] Fault-injection table: correct and missed go-around calls.
- [ ] `docs/fusion.md` written.

### Phase 6 — Pilot HUD

**Build:** extend `hud/` to a full overlay on the live stream (OpenCV, or a web front end over
WebSocket): synthetic runway outline, localizer and glideslope bars, distance, height, mode,
confidence, GO AROUND. Side-by-side recording of raw and HUD views.

**Exit:** a fog approach video in which the synthetic outline stays on the real runway after the
runway disappears from view.

### Phase 7 — Closed-loop landing

**Build**
- Step 1, virtual ILS: write deviations into the c172p's NAV1 deflection properties and let its
  autopilot fly. **Gate:** if this does not work within 2 days, go to step 2.
- Step 2, own controllers: reuse `control/approach.py`'s laws, fed by `NavState` instead of truth,
  through `/controls/flight/*` (bank for centreline, pitch for glideslope, throttle for speed).
- Flare below ~15 m: radar altimeter for height; centreline and edge-line tracking for alignment
  once the corners leave the image.
- Batch runner: 50 approaches, randomised start offsets, wind and visibility, fully automated,
  logged.

**Exit criteria (`results/phase7.md`)**
- [ ] Touchdown dispersion scatter (lateral vs along-track from the aim point).
- [ ] Success rate by condition; each go-around and whether it was correct.
- [ ] `docs/control.md` written.

### Phase 8 — Real-time pipeline (alongside 6–7)

**Build:** profile each stage; export the detector to ONNX (`onnx`, `onnxruntime` are in the
`train` extra); TensorRT FP32/FP16/INT8 with INT8 calibrated on v1 train; one CUDA kernel that
resizes and normalises in one pass, compared with OpenCV on CPU. Budget: 33 ms per frame.
Jetson Orin Nano optional.

**Exit:** latency and FPS per precision; INT8's change in corner error at long range; kernel
speedup (`results/phase8.md`).

### Phase 9 — Packaging (after the milestone, and the final week)

- README: demo video first, one-line problem, architecture diagram, one generated results table
  per phase.
- 4–6 page technical write-up from the `docs/` notes.
- Honest limitations: simulated imagery and IMU, one airport, no certification claims.
- Final demo video: night approach, GPS off, HUD, estimated vs true path, touchdown.
- Resume line with the two strongest numbers.
- Be able to answer the questions in `docs/BUILD_PLAN.md` section 8 without notes.

---

## 5. Schedule

The original plan (`docs/BUILD_PLAN.md` section 6) is 14 part-time weeks from 2026-10-25. Phases
0 and 3a finished on time (week 3); Phase 1 capture and Phase 2 are running about two weeks
behind. Re-baselined from 2026-12-02:

| Weeks from 2026-12-02 | Geometry / fusion track | Perception track | Output |
|---|---|---|---|
| 1 | Commit IPPE planarity fix; IMU sim | First training run, evaluation, `phase2.md` | First detection table |
| 2 | ESKF propagation on truth | Continue v1 capture; flown approaches; uncertainty, refinement | Detector v1 |
| 3 | 3b integration, gating | Retrain on more data; no-runway frames | End-to-end table |
| 4 | Basic HUD, README, clip | Fixes from error analysis | **Milestone** |
| 5–6 | Light model, matching | Blob detection, mode selector | Night results |
| 7–8 | ESKF updates, gating, integrity | Fault-injection runs | Fusion results |
| 9 | HUD | Video capture | HUD video |
| 10–11 | Controllers, flare | Batch runs | Dispersion plot |
| alongside | — | Phase 8 export and profiling | Latency table |
| 12 | Write-up | Demo edit | Release |

If time runs short, cut in this order: LARD, synthetic IR, Jetson, TensorRT INT8, virtual-ILS
step (go straight to own controllers). Do not cut the milestone, fusion or the final demo.

---

## 6. Decision gates and fallbacks

| Risk | Signal | Response |
|---|---|---|
| Labels drift from the render | QA RMS > 1 px, or a consistent offset | Recheck `apt.dat` geometry, asphalt margin, terrain height from the sim |
| Detector fails beyond 3 km | Detection-rate curve drops early | Larger input, crop around the predicted runway, more far-range frames |
| IPPE picks the wrong candidate far out | Pose jumps in evaluation | Choose by the filter prior; aided pose |
| Night lights not rendered as modelled | Missing approach or edge lights | Check ALS; reduced light model of what is visible |
| Filter inconsistent | NEES/NIS out of bounds | Inflate vision covariance from calibrated `sigma_px`; check time stamps |
| Autopilot will not follow virtual ILS | 2-day gate in Phase 7 | Own controllers from `control/approach.py` |
| No local GPU | Training slow | Colab / rented GPU; keep ResNet-18 |
