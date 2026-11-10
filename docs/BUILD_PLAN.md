# Chakora build plan

A simulated aircraft that lands at night with GPS off. A forward camera finds the runway or its lights, the runway's known geometry gives the aircraft's pose, an inertial filter carries it through dropouts, and the result guides a pilot or flies the approach.

**Final demo:** a 2–3 minute night approach to VOTV runway 14 with GPS disabled, showing the HUD, estimated vs true path, and touchdown on the centreline.

**Timeline:** 14 weeks part-time. Weeks 1–7 produce a complete, showable project; apply then.

---

## 1. What makes this plan different from a phase list

1. **Two tracks from week 2.** The geometry track (pose, fusion, guidance) runs on *synthetic corners*: true corners projected from a known pose, plus controlled noise. It never waits for the detector. The perception track (data, detector) runs alongside and plugs in at week 6. The two meet at one interface (section 3).
2. **Ground truth is proven before it is used.** Every label comes from projecting known geometry through the true pose. That pipeline gets a hard pass/fail check (≤1 px RMS reprojection) before any dataset is built on it.
3. **Two capture modes.**
   - *Placed-pose capture:* freeze the sim, set the aircraft's position and attitude, render, save. Deterministic, decorrelated frames, exact pairing of image and state. Used for the detection dataset.
   - *Flown capture:* real approaches with timestamped streams. Used for fusion, HUD and closed loop, where time matters.
4. **Every phase ends in a number** produced by one evaluation harness on fixed, seeded test sets. README tables are generated from it, not typed.
5. **Decision gates** with named fallbacks, so a blocked tool costs days, not weeks.

---

## 2. System fixed choices

| Item | Choice | Reason |
|---|---|---|
| Simulator | FlightGear 2024.1 LTS | Realistic night lighting, property tree for state and control |
| Aircraft | c172p (default) | Well supported, stable autopilot, slow approach (~65 kt) gives more frames per km |
| Runway | VOTV 14 (approach from NW) | Long, lit, real Indian runway |
| Camera | 1920×1080, 50° horizontal FOV, pinhole, no distortion | fx ≈ 2059 px. Narrow enough for range, wide enough for ~10° crab plus lateral offsets |
| Camera mount | On the aircraft centreline, fixed offset from the CG, fixed down-tilt (tune so the threshold is near image centre on a 3° path) | One rigid transform, measured once |
| World frame | ENU, origin at the runway-14 landing threshold (displaced 406 m from the pavement end), MSL heights | Metric, flat, runway-aligned axes are one rotation away |
| Runway geometry for labels | FlightGear's own `apt.dat` for VOTV, checked against OurAirports | Labels must match what the renderer draws |
| Python | 3.10+ (installed), pinned deps | |
| Training compute | Colab / rented GPU | Only for Phase 2 and 8 |

The camera spec lives in `configs/camera.yaml`. Changing it later invalidates the dataset, so freeze it at the end of week 1.

### Expected error budget (small-angle model, 1 px corner noise)

These set expectations; the Phase 3 Monte Carlo replaces them (`results/phase3a.md`). The lateral column assumes the attitude is known exactly. From four corners alone roll is poorly observed, and the measured lateral error is 2–6× larger; an attitude reference recovers about half of that, and the rest needs the filter.

| Distance to threshold | Runway width in image | Range error | Lateral error |
|---|---|---|---|
| 1 km | ~94 px | ~15 m | ~0.5 m |
| 2 km | ~47 px | ~60 m | ~1 m |
| 4 km | ~24 px | ~240 m | ~2 m |

Range error grows with distance squared; angular errors stay near σ/fx ≈ 0.5 mrad. So express guidance as **angular deviations** (like ILS localizer and glideslope), which vision measures well, and treat range as the weak quantity that the filter and altimeter must support.

---

## 3. Module interfaces

Every module talks through these types (`src/chakora/types.py`). Swapping synthetic corners for the real detector, or IPPE for another solver, changes nothing downstream.

```text
FrameRecord          # one row of the dataset (Parquet), one per image
  frame_id, approach_id, capture_mode {placed, flown}, t_sim [s], image_path
  lat, lon, alt_msl, roll, pitch, heading_true           # true aircraft state
  pos_enu[3], R_enu_body[3x3]                             # derived
  K[3x3], R_body_cam[3x3], cam_offset_body[3]             # camera, constant per dataset
  corners_px[4x2], corners_visible[4], mask_path          # auto-labels (corners + filled runway mask)
  state_image_dt_s                                        # flown capture: gap between image and state samples
  condition {day, dusk, night, fog, rain}, visibility_m, sun_elev_deg

CornerDetection      # detector output
  t, corners_px[4x2], conf[4], cov_px[4x2x2] or sigma_px[4], valid

LightDetections      # night detector output
  t, blobs_px[Nx2], intensity[N]

PoseEstimate         # single-image pose
  t, pos_enu[3], R_enu_body[3x3], cov[6x6], method {ippe, lights}, reproj_rms_px

NavState             # filter output
  t, pos_enu, vel_enu, q_enu_body, bias_acc, bias_gyro, cov[15x15], integrity {ok, degraded, go_around}

Guidance             # pilot / autopilot facing
  t, loc_dev_deg, gs_dev_deg, lateral_m, vertical_m, dist_to_thr_m, height_agl_m
```

Corner order everywhere: near-left, near-right, far-right, far-left, as seen on final approach.

---

## 4. Repo layout (target)

```text
configs/        runway_votv.yaml, camera.yaml, sim.yaml, splits.yaml, filter.yaml
src/chakora/
  config.py     types.py
  geometry/     frames, camera, runway, lights (Phase 4)
  sim/          fg_props (telnet/HTTP property client), fg_capture, approach_scripts, jsbsim_fallback
  dataset/      record schema, writer, manifest, splits, lard import
  detection/    model wrapper, line refinement, export
  pose/         ippe, light matching, mount transform, guidance
  fusion/       imu_sim, eskf, gating, integrity
  control/      virtual_ils, pid, flare
  hud/          overlay renderer
  eval/         metrics, plots, report
scripts/        one entry point per job (capture, label, train, evaluate, fly)
tests/          unit tests per module + golden-file tests on fixed frames
results/        generated tables and plots (committed); raw data stays out of git
docs/           geometry, sim, detection, pose, fusion, control write-ups
```

Engineering rules: config-driven scripts, every random process seeded, `ruff` + `pytest` on every push through GitHub Actions, datasets described by a manifest (counts, conditions, hash) and stored outside git.

---

## 5. Phases

### Phase 0 — Geometry core and FlightGear spike (week 1)

**Build**
- `geometry/frames.py`: geodetic→ENU, body→ENU rotation (ZYX heading-pitch-roll), camera→body rotation with tilt.
- `geometry/camera.py`: K from FOV, projection with in-front mask, camera pose from aircraft state including mount offset.
- `geometry/runway.py`: four corners in ENU from config.
- `scripts/project_runway.py`: aircraft 3 km out on a 3° path; draw the projected runway.
- `sim/fg_props.py`: read and write properties (FlightGear telnet props server or HTTP `/json/`).
- FlightGear spike: launch at VOTV with fixed window size and FOV, freeze, place the aircraft, take a screenshot, read back state.

**Tests:** point on optical axis → image centre; FOV edge → image edge; 50 m left offset → runway shifts right; above glide path → runway moves down and grows taller; rotation matrices orthonormal with det 1; ENU against `pymap3d` to < 1 mm.

**Exit criteria**
- [ ] Projection overlay on **5 placed FlightGear frames** (varied distance, offset, roll) with corner error ≤ 2 px each.
- [ ] `docs/geometry.md` covers frames, K, projection chain, mount transform, threshold choice.
- [ ] `configs/camera.yaml` frozen.

**Gate (end of week 1):** if FlightGear cannot produce a frame of known FOV paired with known state, switch to the fallback (JSBSim for dynamics + own renderer of runway, lights and terrain plane via OpenGL/pyrender). Night realism drops; everything else proceeds.

### Phase 1 — Data pipeline (weeks 2–3, perception track)

**Build**
- `sim/fg_capture.py`: placed-pose capture loop (freeze → set pose, time of day, visibility → wait for render settle → screenshot → read back state → write `FrameRecord`).
- Pose sampler: approach corridor from 8 km to 200 m; lateral offset ±150 m (wider far out), vertical ±1.5° around the glide path, roll ±10°, crab ±10°, pitch consistent with approach attitude. Stratified by distance so far frames are not under-represented.
- Auto-labeller: project corners, mark visibility, reject frames where the runway is fully off-image. Also write a runway mask (projected polygon filled, clipped to the image) for edge refinement and a later segmentation baseline.
- Capture discipline: files named by `frame_id`, never wall-clock time; disk writes go through a queue drained outside the capture step, so capture never waits on I/O and I/O never drops a frame.
- Label QA: on 50 random frames, fit runway edges with line detection and compare to labels; report RMS.
- Flown capture: scripted autopilot approaches with property streaming at 50 Hz and frame grabs at 10 Hz, both stamped with `/sim/time/elapsed-sec`.
- LARD import into the same schema (second renderer, for generalisation testing).

**Dataset target (v1)**

| Condition | Placed frames | Flown approaches |
|---|---|---|
| Day | 8,000 | 10 |
| Dusk | 4,000 | 5 |
| Night | 8,000 | 10 |
| Fog (vis 1–5 km) | 4,000 | 5 |
| Rain | 2,000 | 3 |

**Splits:** by pose-sampler seed and approach, never by frame. Test set fixed at v1 and never trained on. Extra held-out sets: LARD runways (cross-renderer), and one unseen time-of-year.

**Exit criteria**
- [ ] Label reprojection RMS ≤ 1 px on the QA set (this is the accuracy ceiling for everything later).
- [ ] Dataset v1 with manifest, condition counts and distance histogram in `results/phase1.md`.
- [ ] Flown approaches replay with image and state in sync (overlay check on 3 approaches).
- [ ] Sync audit in `results/phase1.md`: frames requested vs saved (target 100%), and the image-to-state time gap for flown capture (max and 99th percentile).

### Phase 3a — Pose from synthetic corners (weeks 2–3, geometry track)

Starts in parallel with Phase 1, before any detector exists.

**Build**
- `pose/ippe.py`: `cv2.solvePnP(..., SOLVEPNP_IPPE)` on the 4 corners; choose between the two IPPE solutions by reprojection error and plausibility (camera above the runway plane, in front of the threshold).
- Mount transform camera pose → aircraft pose.
- `pose/guidance.py`: localizer and glideslope deviation (degrees), lateral and vertical deviation (metres), distance to threshold, height above threshold.
- Monte Carlo: true poses along the corridor, Gaussian corner noise σ = 0.5, 1, 2, 4 px, 1,000 trials per point.
- Pose covariance from the PnP Jacobian (needed by the filter).

**Exit criteria**
- [ ] Zero-noise pose matches truth to numerical precision.
- [ ] Plots: position and angle error vs distance for each σ, compared with the section 2 budget.
- [ ] Predicted covariance matches Monte Carlo spread within 20%.
- [ ] Ambiguity analysis: where IPPE picks the wrong solution, and how often.

### Phase 2 — Runway corner detector (weeks 4–5, perception track)

**Build**
- Baseline: YOLO pose model (one class, 4 ordered keypoints), fine-tuned on dataset v1. Input 1280 px wide, letterboxed.
- Augmentation: blur, noise, brightness/contrast, haze, JPEG artefacts, small rotations. No horizontal flip (it swaps left and right).
- Sub-pixel refinement: around each predicted corner, fit the runway edge and threshold lines (gradient-based line fit in a local window) and intersect them. Keep the refined corner only if the fit is good.
- Per-corner uncertainty: from keypoint confidence, calibrated against measured error on validation, written into `CornerDetection.sigma_px`.
- No-runway frames in training and test (looking away, runway out of frame) to measure false detections.

**Exit criteria (targets on the test split; adjust after the first run)**
- [ ] Detection rate ≥ 95% within 4 km in day, reported per 1 km bin out to 8 km, per condition.
- [ ] Median corner error ≤ 2 px within 4 km in day; refinement shows a measurable gain at long range.
- [ ] False detection rate on no-runway frames reported.
- [ ] Cross-renderer result on LARD reported, even if poor.

### Phase 3b — Integrate detector with pose (weeks 6–7) → **milestone**

**Build**
- Full chain on real frames: detector → refinement → IPPE → guidance, with gating (reject when reprojection RMS or corner confidence is out of bounds).
- Evaluation on test approaches: lateral, vertical and range error vs distance, by condition.
- Basic HUD (subset of Phase 6): projected runway outline from the estimated pose, deviation bars, distance.
- README with architecture diagram, results tables, and a 30-second clip.

**Exit criteria**
- [ ] End-to-end error vs distance tables in `results/phase3.md`, alongside the synthetic Monte Carlo curve for the measured corner noise.
- [ ] Guidance deviations reported in degrees and compared to ILS behaviour in plain language only where the numbers support it.
- [ ] **Milestone: README, clip, results. Start applying.**

### Phase 4 — Night and low-visibility mode (weeks 8–9)

**Build**
- `geometry/lights.py`: 3D light model from FlightGear's `apt.dat` lighting codes for VOTV 14: edge lights, threshold and end lights, approach lighting, PAPI. Match spacing to what is rendered.
- Blob detector: adaptive threshold + connected components with sub-pixel centroids; reject by size and shape.
- Matching: predict light positions from the filter's prior pose (or a coarse search when cold), associate by nearest neighbour, RANSAC over pose hypotheses, then refine with PnP on all inliers.
- Mode selector: surface mode vs light mode from image brightness and each mode's quality metrics, with hysteresis.
- Optional: synthetic IR rendering.

**Exit criteria**
- [ ] Night pose error vs distance, compared with day surface mode.
- [ ] Detection range in fog for each mode.
- [ ] Dusk-to-night flown approach showing mode switching without jumps.

### Phase 5 — Visual-inertial fusion and integrity (weeks 10–11)

**Build**
- `fusion/imu_sim.py`: 100 Hz accelerometer and gyro from flown truth, with white noise, bias random walk and a turn-on bias (tactical-to-consumer grade parameters in `configs/filter.yaml`).
- `fusion/eskf.py`: error-state EKF, 15 error states (position, velocity, attitude, accel bias, gyro bias). IMU propagation at 100 Hz; updates from vision pose (10 Hz, with its covariance), barometric altitude, and radar altimeter below 2,500 ft.
- Latency handling: vision measurements stamped at exposure time, applied by re-propagating from a short state buffer.
- Gating: NIS chi-squared test per update; log every rejection.
- Integrity: horizontal and vertical protection levels from covariance; alert limits per height band; output `go_around` when a limit is exceeded below a decision height. Thresholds in config.
- Fault injection: fog bank at 2 km, glare frames, wrong runway (parallel taxiway), 5/10/20 s vision blackout, biased IMU.

**Exit criteria**
- [ ] Position error with vs without fusion on flown test approaches.
- [ ] Drift during 5/10/20 s blackouts.
- [ ] Filter consistency: NEES/NIS within chi-squared bounds over test approaches.
- [ ] Integrity: correct and missed go-around calls in a fault-injection table.

### Phase 6 — Pilot HUD (week 12)

**Build:** OpenCV overlay on the camera stream (or a web front end over WebSocket): synthetic runway outline, localizer and glideslope bars, distance, height, mode, confidence, GO AROUND. Side-by-side recording of raw and HUD views.

**Exit:** a fog approach video where the synthetic outline stays on the real runway after it disappears from view.

### Phase 7 — Closed-loop landing (weeks 13–14)

**Build**
- Step 1: virtual ILS. Write deviations into the c172p's NAV1 deflection properties and let its autopilot fly. **Gate:** if the autopilot cannot be driven this way within 2 days, skip to step 2.
- Step 2: own controllers through `/controls/flight/*`: lateral (track centreline via bank command), vertical (glideslope via pitch, speed via throttle).
- Flare below ~15 m: radar altimeter for height, centreline and edge-line tracking for alignment, as corners leave the image.
- Batch runner: 50 approaches with randomised start offsets, wind and visibility, fully automated, results logged.

**Exit criteria**
- [ ] Touchdown dispersion scatter (lateral vs along-track from the aim point).
- [ ] Success rate by condition; go-arounds and whether each was correct.

### Phase 8 — Real-time pipeline (alongside 6–7)

**Build:** profile each stage; export the detector to ONNX; TensorRT FP32/FP16/INT8 (INT8 calibrated on dataset v1); one CUDA preprocessing kernel (resize + normalise in one pass) compared with OpenCV CPU; latency budget of 33 ms per frame. Jetson Orin Nano optional.

**Exit:** latency and FPS per precision, INT8 corner-error change at long range, kernel speedup.

### Phase 9 — Packaging (after milestone, and final week)

README (demo video first, one-line problem, architecture diagram, one results table per phase), 4–6 page technical write-up, honest limitations (simulated imagery and IMU, no certification guarantees), resume line with the strongest two numbers.

---

## 6. Week-by-week

| Week | Geometry track | Perception track | Output |
|---|---|---|---|
| 1 | Phase 0 core | FlightGear spike | 5-frame overlay ≤ 2 px; **gate** |
| 2 | 3a: IPPE + guidance | 1: placed capture + labeller | Label QA ≤ 1 px |
| 3 | 3a: Monte Carlo, covariance | 1: dataset v1, flown capture, LARD | Dataset manifest, error-vs-distance curves |
| 4 | Filter design notes, IMU sim | 2: baseline detector | First detection-rate table |
| 5 | ESKF propagation on truth | 2: augmentation, refinement, uncertainty | Detector v1 |
| 6 | 3b: integrate detector | 3b | End-to-end table |
| 7 | Basic HUD, README | Fixes from error analysis | **Milestone** |
| 8–9 | Light model, matching | Blob detection, mode selector | Night results |
| 10–11 | ESKF updates, gating, integrity | Fault injection runs | Fusion results |
| 12 | HUD | Video capture | HUD video |
| 13–14 | Controllers, flare | Batch runs | Dispersion plot |
| alongside | — | Phase 8 export and profiling | Latency table |
| final | Write-up | Demo edit | Release |

---

## 7. Risks

| Risk | Signal | Response |
|---|---|---|
| FlightGear capture or FOV control unreliable | Week 1 overlay > 2 px or unstable | Check FOV axis, eye-point offset, true vs magnetic heading; else JSBSim + own renderer |
| OurAirports vs rendered runway mismatch | Consistent offset in overlays | Use `apt.dat` geometry for labels |
| Night lighting not rendered as expected | Missing approach or edge lights | Check ALS settings; fall back to a reduced light model of what is visible |
| Detector fails beyond 3 km | Detection rate curve drops early | Higher input resolution, crop around predicted runway from filter prior |
| IPPE ambiguity flips at long range | Pose jumps in Monte Carlo | Use filter prior to pick the solution |
| No local GPU | Training slow | Colab / rented GPU; keep the model small |
| Autopilot can't be driven by virtual ILS | Gate in Phase 7 | Own PID controllers |

---

## 8. Questions to answer without notes

- Why does range error grow with distance squared while angular error stays roughly constant?
- Why IPPE for four coplanar points, and where does it become ambiguous?
- How does the filter recover from a wrong IMU bias, and what shows it in the plots?
- How does the system know it should not be trusted, and what does it do?
- What changes with a real camera: calibration, distortion, rolling shutter, vibration, time sync?
- Why did INT8 help or hurt corner accuracy at long range, and how was that checked?
