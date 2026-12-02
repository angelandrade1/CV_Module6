"""
README
------
Purpose
    This script calibrates video mode directly from Video 1, where the Module 2 checkerboard (9 x 6 inner
    corners, 25 mm squares) is held flat-on and then tilted to several angles (Zhang 2000).

    1. Finds the board in every frame from the start of the board segments: OpenCV findChessboardCorners +
       cornerSubPix. The corners are saved and reused; finding them again (--redetect) takes about 40 s on an
       Apple M4 Pro. These corners are also the ground truth for the two-frame tracking validation.
    2. Picks calibration frames: every 6th frame of the tilted segment (varied orientations, needed to fix
       the focal length) and every 12th of the flat segment (positions across the image).
    3. Compares four lens models by their reprojection error on HELD-OUT frames (fit on even-numbered picks,
       test on odd-numbered): k1 / k1,k2 / k1,k2,p1,p2 / k1 with the principal point fixed at the center.
       The model with the lowest held-out error is refitted on all picks.
    4. Compares the result with the Module 2 photo-mode intrinsics scaled to 1920 px wide.

Usage
    python calibrate_video.py              # calibrate from the saved corners (output/calibration/board_corners.json)
    python calibrate_video.py --redetect   # find the board in every frame again, then calibrate

Inputs   data/videos/IMG_0468.mov, data/recordings.json,
         data/partB/photo_calibration.json (Module 2's photo-mode intrinsics, for the comparison only)
Outputs  output/calibration/board_corners.json   corners (54 x 2) for every frame where the board was found
         output/calibration/video_calibration.json  K, distortion, model comparison, uncertainties

Requirements: numpy, opencv-python; ffprobe (part of ffmpeg) on the PATH
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

import m6_common as C

OUTDIR = os.path.join(C.OUT, "calibration")
CORNERS = os.path.join(OUTDIR, "board_corners.json")
PHOTO = os.path.join(C.DATA, "partB", "photo_calibration.json")   # Module 2 photo-mode intrinsics (comparison only)
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
MODELS = {
    "k1": cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    "k1_k2": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    "k1_k2_p1_p2": cv2.CALIB_FIX_K3,
    "k1_centre": cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_PRINCIPAL_POINT,
}


def board_points(cfg):
    b = cfg["checkerboard"]
    obj = np.zeros((b["inner_cols"] * b["inner_rows"], 3), np.float32)
    obj[:, :2] = np.mgrid[0:b["inner_cols"], 0:b["inner_rows"]].T.reshape(-1, 2) * b["square_mm"]
    return obj, (b["inner_cols"], b["inner_rows"])


def detect(gray, pattern):
    """Board corners (N x 2, float) or None. Classic detector + sub-pixel refinement (the faster SB detector
    misses this board, which is only about 230 px wide in the video)."""
    ok, c = cv2.findChessboardCorners(gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
                                      | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), SUBPIX).reshape(-1, 2)


def _detect_range(args):
    a, b, pattern = args
    v = C.Video("v1")
    out = {}
    for i in range(a, b):
        c = detect(cv2.cvtColor(v.frame(i), cv2.COLOR_BGR2GRAY), pattern)
        if c is not None:
            out[i] = c.tolist()
    return out


def consistent_order(corners):
    """findChessboardCorners may list the corners from either end (the 9 x 6 board looks the same turned 180
    degrees). Re-order every frame so corner 0 stays next to the previous frame's corner 0."""
    prev = None
    out = {}
    for i in sorted(corners):
        c = np.array(corners[i])
        if prev is not None and np.linalg.norm(c[0] - prev[0]) > np.linalg.norm(c[-1] - prev[0]):
            c = c[::-1]
        out[i] = c
        prev = c
    return out


def detect_all(redetect=False):
    if os.path.exists(CORNERS) and not redetect:
        d = json.load(open(CORNERS))
        return {int(k): np.array(v) for k, v in d["corners"].items()}, d
    cfg = C.recordings()["videos"]["v1"]
    _, pattern = board_points(cfg)
    v = C.Video("v1")
    start = v.index(min(s["start"] for s in cfg["segments"] if s["id"].startswith("board")) - 1.5)
    edges = np.linspace(start, v.n, 9).astype(int)
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        parts = pool.map(_detect_range, [(edges[k], edges[k + 1], pattern) for k in range(len(edges) - 1)])
    raw = {}
    for p in parts:
        raw.update(p)
    corners = consistent_order(raw)
    meta = dict(video="v1", pattern=list(pattern), first_frame=int(start), last_frame=int(v.n - 1),
                n_searched=int(v.n - start), n_found=len(corners),
                missed=[i for i in range(start, v.n) if i not in corners],
                corners={str(k): np.round(c, 4).tolist() for k, c in corners.items()})
    C.save_json(meta, CORNERS)
    return corners, meta


def pick_frames(corners, v, cfg):
    seg = {s["id"]: s for s in cfg["segments"]}
    tilt = [i for i in sorted(corners) if v.times[i] >= seg["board_tilt"]["start"]]
    flat = [i for i in sorted(corners) if seg["board_flat"]["start"] <= v.times[i] < seg["board_flat"]["end"]]
    return tilt[::6] + flat[::12], len(tilt), len(flat)


def reprojection_rms(obj, img_pts, K, dist):
    errs = []
    for ip in img_pts:
        ok, rv, tv = cv2.solvePnP(obj, ip, K, dist)
        pr, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        errs.append(np.sum((pr.reshape(-1, 2) - ip.reshape(-1, 2)) ** 2, 1))
    return float(np.sqrt(np.mean(np.concatenate(errs))))


def calibrate(corners):
    cfg = C.recordings()["videos"]["v1"]
    v = C.Video("v1")
    obj, pattern = board_points(cfg)
    picks, n_tilt, n_flat = pick_frames(corners, v, cfg)
    size = (v.w, v.h)
    ip = {i: corners[i].astype(np.float32).reshape(-1, 1, 2) for i in picks}
    fit_set, test_set = picks[0::2], picks[1::2]
    K0 = np.array([[1500.0, 0, v.w / 2], [0, 1500.0, v.h / 2], [0, 0, 1]])
    comparison = []
    for name, flags in MODELS.items():
        f = flags | cv2.CALIB_USE_INTRINSIC_GUESS
        rms, K, dist, _, _ = cv2.calibrateCamera([obj] * len(fit_set), [ip[i] for i in fit_set], size, K0.copy(), None, flags=f)
        held = reprojection_rms(obj, [ip[i] for i in test_set], K, dist)
        comparison.append(dict(model=name, fit_rms_px=float(rms), heldout_rms_px=held,
                               fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                               dist=dist.ravel()[:5].tolist()))
    best = min(comparison, key=lambda c: c["heldout_rms_px"])
    flags = MODELS[best["model"]] | cv2.CALIB_USE_INTRINSIC_GUESS
    rms, K, dist, rvecs, tvecs, sd_int, _, per_view = cv2.calibrateCameraExtended(
        [obj] * len(picks), [ip[i] for i in picks], size, K0.copy(), None, flags=flags)
    sd = sd_int.ravel()
    dist = dist.ravel()[:5]

    # board pose for every frame with the board (distance and tilt), using the final intrinsics
    poses = {}
    for i, c in corners.items():
        ok, rv, tv = cv2.solvePnP(obj, c.astype(np.float32), K, dist)
        R, _ = cv2.Rodrigues(rv)
        poses[i] = dict(z_mm=float(tv[2, 0]), tilt_deg=float(np.degrees(np.arccos(abs(R[2, 2])))))
    seg = {s["id"]: s for s in cfg["segments"]}
    flat_z = [poses[i]["z_mm"] for i in corners if seg["board_flat"]["start"] <= v.times[i] < seg["board_flat"]["end"]]
    tilt_deg = [poses[i]["tilt_deg"] for i in picks if v.times[i] >= seg["board_tilt"]["start"]]

    # Module 2 photo mode, scaled to 1920 px wide (what reusing it would have meant)
    photo = json.load(open(PHOTO)) if os.path.exists(PHOTO) else None
    photo_cmp = None
    if photo:
        s = v.w / photo["image_size"]["width"]
        fx_s = photo["fx"] * s
        photo_cmp = dict(fx_photo=photo["fx"], photo_size=[photo["image_size"]["width"], photo["image_size"]["height"]],
                         fx_photo_scaled=fx_s, crop_factor=float(K[0, 0] / fx_s),
                         hfov_photo_deg=photo["fov_deg"]["horizontal"],
                         board_z_if_photo_scaled_mm=float(np.median(flat_z) * fx_s / K[0, 0]))
    out = dict(
        image_size=[v.w, v.h], model=best["model"], K=K.tolist(), dist=dist.tolist(),
        fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
        std=dict(fx=float(sd[0]), fy=float(sd[1]), cx=float(sd[2]), cy=float(sd[3]), k1=float(sd[4])),
        rms_px=float(rms), per_view_rms_px=dict(median=float(np.median(per_view)), max=float(np.max(per_view))),
        hfov_deg=float(np.degrees(2 * np.arctan(v.w / 2 / K[0, 0]))),
        vfov_deg=float(np.degrees(2 * np.arctan(v.h / 2 / K[1, 1]))),
        frames_used=len(picks), frames_tilt_available=n_tilt, frames_flat_available=n_flat,
        frames_fit=len(fit_set), frames_heldout=len(test_set), model_comparison=comparison,
        tilt_deg=dict(median=float(np.median(tilt_deg)), p90=float(np.percentile(tilt_deg, 90)), max=float(np.max(tilt_deg))),
        board_flat_distance_m=dict(median=float(np.median(flat_z) / 1000), p10=float(np.percentile(flat_z, 10) / 1000),
                                   p90=float(np.percentile(flat_z, 90) / 1000)),
        board_distance_stated_m=cfg["measurements"]["board_distance_m_approx"],
        photo_mode=photo_cmp, picks=picks,
    )
    C.save_json(out, C.CALIB)
    return out


def main():
    ap = argparse.ArgumentParser(description="Calibrate the phone's video mode from the tilted checkerboard in Video 1.")
    ap.add_argument("--redetect", action="store_true", help="re-run the board detection instead of using the cache")
    a = ap.parse_args()
    corners, meta = detect_all(a.redetect)
    print(f"board found in {meta['n_found']} of {meta['n_searched']} frames")
    c = calibrate(corners)
    for m in c["model_comparison"]:
        print(f"  {m['model']:12s} fit {m['fit_rms_px']:.3f} px  held-out {m['heldout_rms_px']:.3f} px  "
              f"fx {m['fx']:.1f}  cx,cy {m['cx']:.1f},{m['cy']:.1f}")
    print(f"chosen {c['model']}: fx {c['fx']:.1f} ± {c['std']['fx']:.1f}, fy {c['fy']:.1f}, cx {c['cx']:.1f}, cy {c['cy']:.1f}, "
          f"k = {np.round(c['dist'], 4).tolist()}, RMS {c['rms_px']:.3f} px, {c['frames_used']} frames")
    print(f"horizontal field of view {c['hfov_deg']:.1f} deg; flat board at {c['board_flat_distance_m']['median']:.2f} m "
          f"(stated about {c['board_distance_stated_m']} m)")
    if c["photo_mode"]:
        p = c["photo_mode"]
        print(f"photo mode scaled to 1920 px: fx {p['fx_photo_scaled']:.1f}; video mode is a {p['crop_factor']:.3f}x tighter crop")
    print(f"written {C.CALIB}")


if __name__ == "__main__":
    main()
