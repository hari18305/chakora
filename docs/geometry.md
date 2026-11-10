# Geometry

How a runway corner in the world becomes a pixel, and every convention that chain depends on. The code is in `src/chakora/geometry/`; the tests that pin each statement down are in `tests/test_frames.py`, `test_camera.py`, `test_camera_pose.py`, `test_runway.py` and `test_projection_chain.py`.

## 1. Frames

There are three right-handed frames. A rotation named `R_a_b` takes a vector written in frame `b` and writes it in frame `a`: `v_a = R_a_b @ v_b`.

| Frame | x | y | z | Origin |
|---|---|---|---|---|
| World (ENU) | east | north | up | displaced threshold of runway 14, on the centreline, at ground level |
| Body | forward (nose) | right wing | down | aircraft reference point (where FlightGear reports position) |
| Camera | image right | image down | forward along the optical axis | camera centre |

The body frame is the usual aerospace one and the camera frame is the OpenCV one, so `cv2.solvePnP` results can be used without relabelling.

### World: geodetic to ENU

`geodetic_to_enu` converts latitude, longitude and height to metres east, north and up of a reference point. It goes through Earth-centred coordinates (ECEF) on the WGS84 ellipsoid:

1. Convert the point and the reference to ECEF.
2. Subtract.
3. Rotate the difference onto the east, north and up directions at the reference.

It agrees with `pymap3d` to under 1 mm out to 10 km.

ENU is a flat frame tangent to the Earth at the origin. The Earth curves away beneath it by `d² / 2R`: 0.7 m at the far end of the runway and 5 m at 8 km. The aircraft's ENU position includes this correctly, because it comes from the full conversion. The runway corners do not, because they are placed on the flat plane `z = 0` (section 4).

Heights are MSL everywhere. The origin height is the ground elevation FlightGear reports under the threshold, 12.15 m, not the published 14 ft (4.3 m).

### Body: aircraft attitude

`rotation_body_to_enu(roll, pitch, heading)` uses the aerospace ZYX sequence:

1. Heading about the down axis, clockwise from true north seen from above.
2. Pitch about the right-wing axis as it is after step 1, positive nose up.
3. Roll about the nose axis as it is after step 2, positive right wing down.

Written out, with `Rz`, `Ry`, `Rx` the elementary rotations:

```text
R_ned_body = Rz(heading) @ Ry(pitch) @ Rx(roll)
R_enu_body = R_ENU_NED @ R_ned_body

R_ENU_NED = [[0, 1,  0],
             [1, 0,  0],
             [0, 0, -1]]
```

`R_ENU_NED` only relabels axes: north-east-down becomes east-north-up. Checks worth remembering: level and heading north, the nose points along +y (north) and the right wing along +x (east); heading 90 puts the nose east; pitch 10 lifts the nose to `(0, cos 10°, sin 10°)`.

Heading is always **true**, never magnetic. FlightGear's `/orientation/heading-deg` is true.

### Camera: mount

`rotation_camera_to_body(cam_pitch, cam_yaw)` describes how the camera is bolted to the airframe. With both angles zero the optical axis lies along the nose:

```text
R_BODY_CAM_ZERO = [[0, 0, 1],      camera z (forward) = body x
                   [1, 0, 0],      camera x (right)   = body y
                   [0, 1, 0]]      camera y (down)    = body z

R_body_cam = Rz(cam_yaw) @ Ry(cam_pitch) @ R_BODY_CAM_ZERO
```

The mount pans first and then tilts, the same order as heading then pitch. Positive tilt is up, positive pan is right. There is no mount roll.

The project camera has `cam_pitch = -3°`, `cam_yaw = 0` and zero offset from the aircraft reference point (`configs/camera.yaml`, frozen). With the aircraft level on a 3° glide path, the −3° tilt points the optical axis straight at the threshold.

## 2. The intrinsic matrix K

The camera is an ideal pinhole: square pixels, no skew, no distortion, principal point at the image centre.

```text
K = [[fx,  0, cx],
     [ 0, fy, cy],
     [ 0,  0,  1]]

fx = fy = (width / 2) / tan(hfov / 2)
cx = width / 2,  cy = height / 2
```

The focal length follows from one fact: a ray at half the horizontal field of view must land on the image edge, half the width from the centre. For 1920×1080 at 50°, `fx = 960 / tan 25° = 2058.6 px`.

The field of view is **horizontal**. FlightGear's `--fov` is also horizontal for a window wider than it is tall, which the spike confirmed.

**Pixel centres.** `K` works on a continuous grid where the image spans `0..width` and the centre is exactly `width / 2`. The pixel with integer index `i` covers `[i, i+1)`, so its centre is at `i + 0.5`. Subtract 0.5 from projected coordinates before drawing on or sampling an image array.

## 3. The projection chain

From an aircraft state to pixels:

```text
1. Camera centre in the world     c       = pos_enu + R_enu_body @ cam_offset_body
2. Camera-to-world rotation       R_enu_cam = R_enu_body @ R_body_cam
3. Extrinsics                     R_cam_world = R_enu_cam.T
                                  t_cam_world = -R_cam_world @ c
4. World point in camera axes     X_cam = R_cam_world @ X_world + t_cam_world
5. Pixel                          [u, v] = (K @ X_cam)[:2] / X_cam[2]
```

Steps 1–3 are `camera_pose_from_aircraft`; steps 4–5 are `project_points`.

`t_cam_world` is the world origin expressed in camera axes, not the camera position. The camera position is `-R_cam_world.T @ t_cam_world`.

A point is only meaningful when its depth `X_cam[2]` is positive. `project_points` returns a mask and sets pixels for points behind the camera to NaN, so they cannot be used by accident.

### Undoing the mount

Pose estimation produces the camera's extrinsics; the aircraft pose is recovered by reversing steps 1–3 (`pose/ippe.py`, `aircraft_pose_from_camera`):

```text
R_enu_body = R_cam_world.T @ R_body_cam.T
pos_enu    = (-R_cam_world.T @ t_cam_world) - R_enu_body @ cam_offset_body
```

### Worked example

Aircraft 3 km before the threshold on a 3° path, level, pointing along the runway:

- Height above the threshold: `3000 × tan 3° = 157.2 m`.
- The −3° tilt puts the middle of the near edge at the image centre, `(960, 540)`.
- Slant range to the threshold: `3000 / cos 3° = 3004.1 m`.
- Near-edge width in the image: `2058.6 × 47.80 / 3004.1 = 32.8 px`.

`scripts/project_runway.py` reproduces this and draws it.

## 4. Runway geometry and the threshold choice

`runway_corners_enu` returns the four corners in the order used everywhere in the project: **near-left, near-right, far-right, far-left**, as a pilot sees them on final.

| Choice | Value | Why |
|---|---|---|
| Source of the end coordinates | FlightGear's `apt.dat` | Labels must match what the renderer draws. OurAirports differs by about 4 m. |
| Runway direction | From the two end coordinates: 135.85° true | The published heading, 136°, is rounded to a whole degree. |
| Origin and near edge | The painted **displaced threshold**, 405.99 m in from the runway 14 pavement end | It is where landings are measured from and it is a sharp painted line. |
| Far edge | The far **pavement end**, 2993.3 m from the origin | Runway 32's displaced threshold only applies to landings from that side; from this side the visible edge is where the asphalt stops. |
| Width | 47.80 m: nominal 45.72 m plus 1.04 m on each side | FlightGear draws about 1 m of asphalt outside each white edge line. A detector sees the asphalt-to-grass edge, so the labels follow it. |
| Height | Flat, every corner at `z = 0` | See below. |

The `use_displaced_threshold=False` option moves only the near edge back to the pavement end. The origin stays at the displaced threshold.

### How flat is "flat"

Two things are ignored by putting all four corners at `z = 0`:

- **Terrain.** FlightGear's ground along the runway varies between 9.7 m and 12.2 m MSL. The far end is 0.6 m below the threshold.
- **Earth curvature.** The far end is a further 0.7 m below the tangent plane.

Together the far corners are about 1.3 m lower than modelled. Seen from 3 km out that is 0.3 px at 1280 px width, so it is left out for now. It is the first thing to revisit if far-corner error shows a consistent vertical bias.

## 5. How this was checked against FlightGear

The Phase 0 spike (`scripts/fg_spike.py`, `scripts/measure_spike.py`) placed the aircraft at known poses, captured frames at 1280×720, and compared the projected outline with the rendered runway.

- **Pose pairing.** With the flight model off (`--fdm=null`), the state read back equals the state set, to 0.00 mm.
- **Approach views** (five frames, 800 m to 5 km, with offsets, roll and crab): the projected side edges are within 1.8 px of the rendered asphalt edge.
- **Look-down views** from 500 m, where one pixel is about 0.4 m: the projected threshold is 0.4 px (about 0.2 m) from the edge of the painted threshold bar, and the projected far end is 0.7 px (about 0.3 m) from where the asphalt stops.

The far end measured 1–2 px short in the approach views. The look-down view shows the geometry is right, so that reading is attributed to the edge being smeared at a grazing angle, not to a geometry error.

## 6. What changes with a real camera

This model is exact for the simulator and optimistic for hardware. A real camera adds:

- **Calibration:** `fx`, `fy`, `cx`, `cy` are measured, not derived from a nominal field of view.
- **Distortion:** radial and tangential terms, applied between steps 4 and 5.
- **Mount:** `R_body_cam` and the offset come from a measured alignment, and flex in flight.
- **Timing:** rolling shutter and the delay between exposure and the attitude sample.
