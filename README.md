# CSc 8830 Computer Vision: Module 6

**Optical flow, motion tracking and structure from motion**

Part A uses two phone videos: 69.6 s with a stationary camera (a person walking, then a checkerboard moved
and tilted) and 52.8 s with a hand-held camera (walking forward, turning, walking with the camera facing
sideways, panning). I compute the optical flow of every frame of both and render it as video. I then turn the
flow into measurements: walking speed, time to contact, the aperture problem, the heading, the rotation angle
and relative depth. Where possible, each one is checked against something that does not come from the flow. The Lucas-Kanade
tracker in `lk_track.py` is written from the equations (OpenCV's tracker is only run for comparison). It is
validated on two consecutive frames of each video against actual pixel locations: 64,692 checkerboard corners
found independently in both frames for Video 1, and template matching for Video 2. Part B reconstructs a flat
object (the front panel of a cereal box), its boundary and the four cameras from four photos and one known
length. The result is checked against the box's height, a tape measure and a single-photo method. No machine
learning is used anywhere.

| Step | Script | What it does |
|---|---|---|
| 1 | [`calibrate_video.py`](calibrate_video.py) | Video-mode camera intrinsics from the tilted checkerboard in Video 1 (Zhang's method), with the lens model chosen on held-out frames. Also finds the board's 54 corners in every frame of the board segments |
| 2 | [`flow_video.py`](flow_video.py) | **Optical flow as video.** Dense flow (Farnebäck, color-coded) and Lucas-Kanade vectors from `lk_track.py` for every frame of both videos, H.264 1280 x 720, plus per-frame statistics |
| 3 | [`analyze_flow.py`](analyze_flow.py) | **What the flow shows.** Walking speed, time to contact, aperture problem, focus of expansion, rotation angle and focal length, parallax vs measured depth |
| 4 | [`two_frame_validation.py`](two_frame_validation.py) | **Tracking vs actual pixel locations.** Checkerboard corners (Video 1) and template matching (Video 2), four solvers compared |
| 5 | [`partB/sfm.py`](partB/sfm.py) | **Part B, structure from motion.** SIFT matches, homographies, own homography decomposition, triangulation, bundle adjustment, boundary, scale, checks |
| 6 | [`partB/figures.py`](partB/figures.py) | The Part B figures |
| 7 | [`validate.py`](validate.py) | Runs every step that has no output yet, then writes `output/validation/summary.json` and every figure |
| tracker | [`lk_track.py`](lk_track.py) | Lucas-Kanade from the equations: single linear step, iteration with bilinear interpolation, pyramid. Library and command-line tool |
| helper | [`m6_common.py`](m6_common.py) | Paths, frame access to the videos, frame times (ffprobe), intrinsics, the flow color wheel, chart style |

Each script starts with a README docstring that explains its method, inputs, options and outputs.
The theory, the derivations and the parts solved by hand are in the PDF report.

## Repository layout

```
calibrate_video.py  flow_video.py  analyze_flow.py  two_frame_validation.py  validate.py
lk_track.py  m6_common.py
partB/sfm.py  partB/figures.py
requirements.txt               numpy, opencv-python, matplotlib, scipy, Pillow
data/
  README.md                    the videos (not committed) and every data file
  recordings.json              segment times and measurements noted while recording
  parallax_rois.json           which object in Video 2 is at which measured depth
  references.json              the sources cited in the report
  partB/images/                the four Part B photos (2576 x 1932)
  partB/views.json             tape-measured camera positions, box size, panel corners marked by eye
  partB/photo_calibration.json photo-mode intrinsics from the Module 2 calibration
output/
  calibration/                 video_calibration.json, board_corners.json (54 corners in 1,199 frames)
  flow/                        v1_dense.mp4, v1_tracks.mp4, v2_dense.mp4, v2_tracks.mp4, v*_flow_stats.csv
  analysis/                    one JSON per measurement, plus per-frame CSVs
  tracking/                    board_all_pairs.csv (one row per corner per pair), v2_pairs.json, summary.json
  demo/                        four exported frame pairs (PNG, JPG, metadata)
  partB/                       sfm.json, cameras.json, points.ply, undistorted/ and rectified/ photos
  validation/                  summary.json, segments.csv, every figure
```

`output/` holds the results of my run, so you can review them without running anything.

## Setup

Python 3 (tested with Python 3.13.0 on macOS, Apple M4 Pro).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The two original videos are **not in the repository** (`IMG_0468.mov` is 134 MB, over GitHub's 100 MiB file
limit). Steps 1 to 4 read every frame of them, so they cannot be run again from this repository; their outputs are
committed in `output/`. These run without the videos:

* `python validate.py`: rebuilds `summary.json` and the figures from the committed outputs (see
  [All steps at once](#all-steps-at-once))
* `python partB/sfm.py` and `python partB/figures.py`: all of Part B
* `python lk_track.py --image1 ... --image2 ...`: the tracker on two committed frames (Step 4)

With the videos in `data/videos/` (see [`data/README.md`](data/README.md)), steps 1 to 4 also need **ffmpeg** with
libx264 on the PATH (`ffprobe` reads the frame times and `ffmpeg` writes the flow videos).

Run every command below from the repository root.

## The videos

| Video | File | Length | Segments |
|---|---|---|---|
| 1, stationary camera | `IMG_0468.mov` | 69.6 s, 2087 frames | walk across (0-13.4 s), walk toward and away (13.4-29.5 s), checkerboard moved flat-on (31.0-53.1 s), checkerboard tilted (53.1-69.6 s) |
| 2, moving camera | `IMG_0470.mov` | 52.8 s, 1584 frames | walk forward (0-15 s), turn 90° (15-20 s), walk with the camera facing sideways (20-38.5 s), pan 90° (38.5-52.8 s) |

iPhone 17 Pro main camera, 1920 x 1080, 30 fps. Segment times and measured distances are in `data/recordings.json`.

## Step 1: Camera calibration in video mode

```bash
python calibrate_video.py              # calibrate from the saved corners
python calibrate_video.py --redetect   # find the board in every frame again first
```

The Module 2 calibration was made in photo mode (2576 x 1932). Video mode uses a different crop of the sensor,
so I calibrated it again from Video 1. The board (9 x 6 inner corners, 25 mm squares) was found in 1,199 of the
1,203 frames searched. 139 of them were used (every 6th tilted frame and every 12th flat-on frame; tilts up to
42.5°). Four lens models were fitted on half of those frames and tested on the other half:

| Lens model | Held-out RMS (px) | fx (px) |
|---|---|---|
| k1 | 0.152 | 1560.0 |
| **k1, k2 (chosen)** | **0.148** | 1564.4 |
| k1, k2, p1, p2 | 0.148 | 1564.4 |
| k1, principal point fixed | 0.151 | 1559.9 |

Refitted on all 139 frames: fx = 1567.1 ± 2.6 px, fy = 1566.3 px, principal point (964.8, 536.5), k1 = 0.127,
k2 = -0.395, RMS 0.182 px, horizontal field of view 63.0°. The flat-on board comes out at 1.40 m (median); it was
noted as about 1.5 m. The photo-mode fx scaled to 1920 px would be 1339.6 px, so video mode is a 1.17x tighter crop.

![Board corners used for the calibration, and the lens models compared on held-out frames](output/validation/fig_calibration.png)

## Step 2: Optical flow as video

```bash
python flow_video.py                    # both videos, in parallel
python flow_video.py --video v2         # one video
python flow_video.py --video v1 --start 0 --stop 300    # short test clip (v1_dense_0_300.mp4, ...)
```

Four videos are written to [`output/flow/`](output/flow/), 1280 x 720 H.264:

* [`v1_dense.mp4`](output/flow/v1_dense.mp4), [`v2_dense.mp4`](output/flow/v2_dense.mp4): dense Farnebäck flow
  (computed at 960 x 540). Hue is the direction of motion, saturation is the speed, white is no motion. The
  color scale is fixed for the whole video (full color at 10 px/frame for Video 1 and 20 px/frame for Video 2).
* [`v1_tracks.mp4`](output/flow/v1_tracks.mp4), [`v2_tracks.mp4`](output/flow/v2_tracks.mp4): the video itself
  with Lucas-Kanade vectors from `lk_track.py` on a 64 px grid. Gray dots mark grid points whose window has no
  texture in two directions (the aperture problem), where the tracker flags the motion as undetermined.

`v1_flow_stats.csv` and `v2_flow_stats.csv` hold one row per frame pair. Per segment, the median over its frame
pairs of each pair's median flow (`output/validation/segments.csv`):

| Video | Segment | Median \|flow\| (px/frame) | Median dx, dy | Share of pixels moving > 1 px |
|---|---|---|---|---|
| 1 | walk across | 0.03 | 0.00, 0.00 | 5.7 % |
| 1 | walk toward and away | 0.05 | 0.00, 0.00 | 10.3 % |
| 1 | board flat-on | 0.05 | 0.00, 0.00 | 8.1 % |
| 1 | board tilted | 0.04 | 0.00, 0.00 | 0.2 % |
| 2 | walk forward | 1.17 | 0.02, 0.26 | 60.8 % |
| 2 | turn | 18.75 | 18.72, -0.36 | 99.3 % |
| 2 | walk sideways | 2.03 | 1.85, 0.20 | 85.5 % |
| 2 | pan | 8.48 | -8.45, -0.25 | 99.5 % |

With the camera still (Video 1) only the person or the board moves, so the median over the frame stays near zero.
With the camera moving (Video 2) the whole frame moves, and the turn and the pan move it almost uniformly.

![One frame of each segment and its color-coded dense flow](output/validation/fig_flow_frames.png)

![Median and 95th-percentile flow over time in both videos](output/validation/chart_flow_timeline.png)

## Step 3: What the optical flow shows

```bash
python analyze_flow.py                         # all six measurements
python analyze_flow.py --only walk approach    # some of them
```

Where possible, each measurement is checked against something that does not use the flow (for the heading
there is no such check, only the consistency of the flow with it). All numbers are in `output/analysis/`.

| Measurement | From the flow | Check |
|---|---|---|
| Walking speed across the frame (Video 1, 4.0 m away) | 0.61 m/s left to right, 0.65 m/s back | silhouette centroid (background subtraction): 0.65 and 0.71 m/s |
| Time to contact walking toward / away (Video 1) | 1/τ from the flow's divergence | head top's rise in the image: same sign in 97 % of 227 frames, correlation of 1/τ 0.68 |
| Speed toward / away from the camera | 0.47 / 0.59 m/s | head top: 0.69 / 0.63 m/s |
| Aperture problem (moving board, 15 x 15 window, 222 pairs) | corners: median error 0.051 px; edges: 1.56 px; blank squares: 2.09 px | the board's exact motion from its homography |
| Heading while walking forward (Video 2, 42 pairs) | focus of expansion at (955, 580) px: 0.4° left and 1.6° below the optical axis | with the rotation removed, the flow points away from it (median cosine 0.999, against 0.361 before) |
| Rotation (Video 2) | turn 90.6°, pan 101.0° | stated 90° each (not measured) |
| Focal length from the pan alone | 1479 px | checkerboard: 1567 px |
| Depth of a tree from parallax (Video 2, t = 34 s) | 3.73 m (far woods at 30 m) to 4.00 m (woods at infinity) | tape: 3.81 m |

* **Speed.** The flow inside the person moves 237 px/s, the silhouette's centroid 254 px/s (flow 6.8 % lower).
  With fx = 1567 px and the measured 4.0 m this gives 0.61 m/s and 0.65 m/s. The swinging limbs move faster
  (90th percentile 11.2 px/frame against a median of 7.9).
* **Time to contact.** Walking away, the two methods agree on the speed (0.59 against 0.63 m/s). Walking toward
  the camera they do not (0.47 against 0.69 m/s; median τ ratio 1.37). Between 17.0 and 23.4 s the head is out of
  the frame, so there is no head-top value to compare with; the 227 compared frames are outside that interval.
* **Aperture problem.** On an edge the motion across the edge is exact (median 0.033 px) and the error is all along
  it (1.56 px). 99.1 % of edge points and 100 % of blank points are flagged by the tracker's eigenvalue test; no
  corner is.
* **Rotation.** One homography H = K R K⁻¹ fits a whole frame of the pan to 0.15 px (median), because rotation
  moves near and far points together. It fits the sideways walk only to 0.48 px (90th percentile 1.98 px), where
  depth matters.

![Speed across the frame from the flow and from the silhouette](output/validation/chart_walk.png)

![Rate of expansion from the flow and from the head top](output/validation/chart_approach.png)

![Points on the board's corners, edges and blank squares, and their tracking errors](output/validation/fig_aperture.png)

![Flow while walking forward, before and after the rotation is removed, with the focus of expansion](output/validation/fig_foe.png)

![Accumulated rotation, homography misfit by segment, and the focal length from the pan](output/validation/chart_rotation.png)

![Parallax with the rotation removed, and the predicted depth of the tree](output/validation/fig_parallax.png)

## Step 4: Tracking validated against actual pixel locations

```bash
python two_frame_validation.py
python lk_track.py --image1 output/demo/v1_board/t.png --image2 output/demo/v1_board/t1.png --points 975.057,692.173 1003.432,690.967
python lk_track.py --video v1 --frame 1531 --points 975.057,692.173 1003.432,690.967    # needs the video
```

**Video 1.** The checkerboard's 54 corners are found independently in frame t and in frame t+1. Each corner
of frame t is tracked into t+1 and compared with the corner found there. This was done for every consecutive pair
in which the board was found in both frames: 64,692 corners in 1,198 pairs, median motion 3.58 px (90th
percentile 6.56 px). The board is flat, so a homography fitted to the corners of t and t+1 gives an upper bound
on the reference's own noise: 0.106 px (median RMS per pair).

| Solver | Median error | 90th percentile | Corners off by > 1 px |
|---|---|---|---|
| Single linear step (the two-frame set-up) | 2.15 px | 5.16 px | 53.8 % |
| Iterated with bilinear interpolation, no pyramid | 0.069 px | 0.140 px | 0.89 % |
| **Iterated + pyramid, used everywhere** | **0.069 px** | **0.140 px** | **0.82 %** |
| OpenCV `calcOpticalFlowPyrLK` (comparison only) | 0.070 px | 0.141 px | 0.79 % |

The single step works only for small motion. Its median error is 0.07 px for corners that moved less than 0.5 px,
1.9 px at 2-4 px of motion and 9.0 px above 8 px. The 529 corners where the pyramidal tracker is off by more than
1 px fall in 80 pairs where the board moved fast (median motion 29.4 px). OpenCV is also off by more than 1 px on
512 of them.

**Video 2.** There is no checkerboard, so the actual position of each of 400 corner features comes from
normalized cross-correlation template matching, refined to sub-pixel with a parabola. It is a search, so it
does not share the tracker's assumptions. Only matches with a correlation above 0.9 are used.

| Pair | Motion (median) | Points | Pyramidal LK vs template match: median / 90th pct. | Single step |
|---|---|---|---|---|
| Pan, frames 1343 → 1344 | 8.9 px | 226 | 0.067 / 0.153 px | 8.58 px |
| Walking sideways, frames 709 → 710 | 2.0 px | 217 | 0.076 / 0.175 px | 1.03 px |

For the pan pair (rotation only), a homography through the matches gives a second reference: the tracker is
0.134 px (median) from it.

The second command runs the tracker on two committed frames (Video 1, frames 1531 and 1532) without the videos:

```
         point (t)      tracked (t+1)     displacement      single step iter  lam_min  lam_max  status
  975.06,  692.17    975.01,  687.32    -0.05,  -4.85    +0.01,  -1.44     2    152.2    179.7  ok
 1003.43,  690.97   1003.39,  686.09    -0.05,  -4.88    +0.09,  -1.22     2    153.5    174.2  ok
```

The corners found by the detector in frame 1532 are (975.106, 687.263) and (1003.358, 686.130)
(`output/demo/v1_board/meta.json`). The tracker is 0.11 px and 0.05 px from them. The single step is 3.5 px and
3.6 px off. The third command reads the same two frames from the video and gives the same positions to about
0.01 px (on my machine the decoded frames differ from the saved PNGs by up to 2 gray levels).

![Three pairs at the 10th, 50th and 90th percentile of motion: corners in t, actual corners in t+1, tracked and single-step positions](output/validation/fig_tracking_pairs.png)

![Error distribution of the four solvers, and median error against motion](output/validation/chart_tracking_errors.png)

![Video 2 pairs: difference between the tracker and template matching at every point](output/validation/fig_v2_pairs.png)

## Step 5: Structure from motion from four viewpoints (Part B)

```bash
python partB/sfm.py        # writes output/partB/
python partB/figures.py    # writes output/validation/*partB*.png
```

The flat object is the front panel of a cereal box (19.5 x 28.5 cm) standing on a desk against a wall. Four
photos were taken with the iPhone's main camera in photo mode (2576 x 1932). The intrinsics are from the Module 2
calibration (fx = 1797.3, fy = 1792.1, principal point (1264.1, 966.8) px, RMS 0.98 px). Camera positions were
measured with a tape from the panel's bottom-left corner; no angles were measured.

| Photo | File | Tape: right, up, back (cm) | Recovered (cm) | Difference | Yaw, tilt down, roll |
|---|---|---|---|---|---|
| A (reference) | `A_IMG_0491.jpg` | 10, 40, 24 | 9.9, 39.1, 23.8 | 0.9 cm | -1.7°, 39.3°, -0.8° |
| B | `B_IMG_0489.jpg` | -24, 40, 36 | -25.3, 39.1, 36.3 | 1.6 cm | 39.9°, 24.9°, -0.4° |
| C | `C_IMG_0490.jpg` | 25, 40, 44.5 | 30.8, 39.6, 42.8 | 6.1 cm | -24.8°, 26.3°, -0.5° |
| D | `D_IMG_0487.jpg` | 10, 50, 59 | 8.3, 47.7, 57.4 | 3.2 cm | 0.1°, 29.2°, -0.4° |

All camera parameters (K, distortion, R, t, position and angles) are in [`output/partB/cameras.json`](output/partB/cameras.json).

The method, in order (details in the docstring of `partB/sfm.py`):
1. undistort the photos; SIFT features inside the hand-marked panel outline; mutual ratio-test matches for all 6 pairs
2. one homography per pair (RANSAC, then a normalized DLT written in `sfm.py`)
3. the pose of each photo relative to A from its homography, with a decomposition written in `sfm.py` (OpenCV's
   `decomposeHomographyMat` agrees to 10⁻⁵ degrees). Of the two possible answers per pair, the right one is the
   one whose plane normal agrees across pairs and that triangulates consistently
4. tracks chained across photos and triangulated; bundle adjustment of all cameras and points, with the points
   free in 3-D (not forced onto a plane)
5. boundary: straight lines fitted to the panel's four edges in every photo, corners where they meet,
   each corner triangulated from all four photos
6. scale from the 19.5 cm width; world origin at the bottom-left corner

Results (`output/partB/sfm.json`):

| Quantity | Result | Check |
|---|---|---|
| Matches fitting one homography | A-B 56, A-C 301, A-D 659, B-C 67, B-D 114, C-D 656 | 0.89-1.03 px RMS |
| Reconstructed points | 1,249 (862 seen in 2 photos, 340 in 3, 47 in 4) | bundle adjustment: 2.09 → 0.38 px RMS |
| Flatness (the points were not forced onto a plane) | 1.41 mm RMS from the best plane | the panel bows out 3.7 mm in the middle |
| **Height of the panel** | **28.68 cm** | **28.5 cm measured with a ruler (+0.6 %)** |
| Corner angles | 89.5° to 90.6° | 90° |
| Camera positions | RMS 3.6 cm, median 2.4 cm, largest 6.1 cm (C) from the tape | the tape is good to about ±2 cm |
| Each camera from its own photo alone (PnP on the four corners) | 1.1 cm RMS from the reconstruction | |
| Leave one photo out | cameras move by 1.4 cm at most; height 28.48 to 28.86 cm | |
| The panel rectified front-on through each camera | lines up with photo A within 1.9 mm | |
| Essential matrix on the A-D matches (5-point method) | rotation 7.7° off the homography's | expected: the essential matrix is degenerate for a plane |

The width is not a check: the scale is set so that the mean of the top and bottom widths is 19.5 cm.

![The four photos with the recovered boundary and the reconstructed points reprojected](output/validation/fig_partB_photos.png)

![Matches between photos A and B (the hardest pair) and C and D](output/validation/fig_partB_matches.png)

![The reconstruction and the cameras, from above and from the side, against the tape measurements](output/validation/fig_partB_scene.png)

![Every corner up close: fitted edge lines, the corner marked by eye and the refined corner](output/validation/fig_partB_boundary.png)

![The panel front-on, rebuilt from each photo through its recovered camera](output/validation/fig_partB_rectified.png)

![Distance of each point from the fitted plane](output/validation/fig_partB_flatness.png)

![Camera position errors by camera and by axis](output/validation/chart_partB_cameras.png)

## All steps at once

```bash
python validate.py                 # runs every step that has no output yet, then the summary and figures
python validate.py --rerun         # runs every step again (with the videos, about 13 minutes on an Apple M4 Pro)
python validate.py --figures-only  # summary and figures from the saved outputs (about 5 s; 35 s with the videos)
```

`output/validation/summary.json` collects every number above. Without the videos, all three modes skip steps 1
to 4 and use their committed outputs. They take the videos' length and size from the saved `summary.json`, and keep
the six figures that show video frames as saved (`fig_flow_frames`, `fig_aperture`, `fig_foe`, `fig_parallax`,
`fig_tracking_pairs`, `fig_v2_pairs`). The summary and the other 13 figures are rebuilt, and `--rerun` runs Part B
again.

With the videos, `--rerun` does not find the checkerboard again: `calibrate_video.py` reuses `output/calibration/board_corners.json`
unless you run it with `--redetect`.

Times on an Apple M4 Pro: `calibrate_video.py --redetect` 40 s, `flow_video.py` 4 min, `analyze_flow.py` 7 min,
`two_frame_validation.py` 2 min, `partB/sfm.py` 15 s.

### Rerunning on another machine

I reran everything from this repository in a fresh environment (Python 3.13.0, OpenCV 5.1, NumPy 2.5,
ffmpeg 9.0). The frames decode with differences of up to 2 gray levels, and RANSAC picks slightly different
samples, so the numbers move a little:

| Result | Committed | Rerun |
|---|---|---|
| Tracking, 64,692 corners: median error pyramidal / single step | 0.069 / 2.15 px | 0.069 / 2.16 px |
| Walking speed from the flow | 0.61 m/s | 0.60 m/s |
| Turn / pan angle | 90.6° / 101.0° | 90.5° / 100.2° |
| Focus of expansion (median) | (955, 580) px | (984, 581) px |
| Tree depth from parallax | 3.73-4.00 m | 3.69-3.95 m |
| Video 2 pan pair (picked as the median of the pan) | frames 1343 → 1344, 0.067 px | frames 1389 → 1390, 0.071 px |
| Part B: points / height / camera RMS | 1,249 / 28.68 cm / 3.56 cm | 1,255 / 28.68 cm / 3.56 cm |

The focus of expansion varies a lot from pair to pair (the middle half of the 42 pairs spans 693 to 1193 px in
x), so its median, and whether the heading is a fraction of a degree left or right, is not stable. With
`--redetect`, the board is found in 1,198 frames instead of 1,199; 99.9 % of the corners agree to within 0.05 px.
About 50 corners in 35 motion-blurred frames refine to different positions, and the calibration then gives
fx = 1563.9 px instead of 1567.1 px (held-out RMS 0.215 px instead of 0.148 px).
