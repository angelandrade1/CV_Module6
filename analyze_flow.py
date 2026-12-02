"""
README
------
Purpose
    Turns the flow of the two recordings into measurements, and checks them, where possible, against something
    that does not come from the flow (a measured distance, the person's height, the checkerboard, a stated angle).
    The focus of expansion has no such check: only how well the flow, with the rotation removed, radiates from it.

    Video 1 (stationary camera)
      walk       Where, which way and how fast the person moves: pixel speed from the flow inside the person,
                 checked against the pixel speed of the person's silhouette (background subtraction, no flow),
                 and converted to m/s with the calibrated fx and the measured 4.0 m. The feet are cut off by the
                 frame at 4 m, so the person's height is used through the head top instead.
      approach   Walking toward / away from the camera: the flow expands / contracts. Its divergence gives the
                 time to contact tau = 2 / div, compared with tau from the rise of the head top above
                 the image center, which uses no flow; speeds toward / away in m/s both ways.
      aperture   Points on the moving checkerboard at corners, on edges and in the middle of squares, tracked with
                 lk_track.py and compared with the exact motion from the board's homography. Corners are
                 tracked; edges give only the motion across the edge; blank squares give nothing.
    Video 2 (moving camera)
      rotation   Turn and pan: frame-to-frame homographies H = K R K^-1. Rotation angle integrated over
                 each segment vs the stated 90 degrees; one homography fits the whole frame (flow independent of
                 depth); the focal length estimated from the pan alone, vs the checkerboard calibration.
      foe        Walking forward: camera translation from the essential matrix; the focus of expansion
                 FOE = K t / t_z; de-rotated flow points away from it.
      parallax   Walking with the camera facing sideways: de-rotated flow is proportional to inverse depth
                . With the fence-line tree (1.83 m) as scale, predicts the depth of the bare tree
                 measured at 3.81 m (regions in data/parallax_rois.json).

Usage
    python analyze_flow.py                 # everything (about 7 minutes on an Apple M4 Pro)
    python analyze_flow.py --only walk approach

    approach reads output/analysis/walk.json (written by walk), so run walk first or together with it.

Inputs   data/videos/*.mov, data/recordings.json, data/parallax_rois.json,
         output/calibration/video_calibration.json, output/calibration/board_corners.json
Outputs  output/analysis/<part>.json (results) for each part, plus per frame / pair: walk_frames.csv,
         approach_frames.csv, aperture_points.csv, rotation_pairs.csv, foe_pairs.csv (parallax has no CSV)

Requirements: numpy, opencv-python, scipy; ffprobe (part of ffmpeg) on the PATH
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from scipy.signal import savgol_filter

import lk_track as L
import m6_common as C

OUTDIR = os.path.join(C.OUT, "analysis")
FARNEBACK = dict(pyr_scale=0.5, levels=4, winsize=21, iterations=3, poly_n=5, poly_sigma=1.1, flags=0)


# ------------------------------------------------------------------ 
# helpers
# ------------------------------------------------------------------
def write_rows(rows, name):
    os.makedirs(OUTDIR, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUTDIR, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def farneback_full(g0, g1, scale=0.5):
    a = cv2.resize(g0, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.uint8)
    b = cv2.resize(g1, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.uint8)
    f = cv2.calcOpticalFlowFarneback(a, b, None, **FARNEBACK) / scale
    return cv2.resize(f, (g0.shape[1], g0.shape[0]), interpolation=cv2.INTER_LINEAR)


def undistort(p, K, dist):
    return cv2.undistortPoints(np.asarray(p, np.float64).reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)


def track_features(I, J, n=1500, quality=0.01, min_dist=10, levels=3, mask=None):
    p0 = cv2.goodFeaturesToTrack(I.astype(np.uint8), n, quality, min_dist, mask=mask)
    if p0 is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    p0 = p0.reshape(-1, 2).astype(np.float64)
    r = L.lk_pyramidal(I, J, p0, levels=levels)
    ok = r["status"] == "ok"
    return p0[ok], r["p1"][ok]


def nearest_rotation(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    return R if np.linalg.det(R) > 0 else -R


def rotation_from_h(H, K):
    """Pure rotation: H ~ K R K^-1. Normalize the scale (det = 1) and project to the nearest rotation."""
    M = np.linalg.inv(K) @ H @ K
    M = M / np.cbrt(np.linalg.det(M))
    return nearest_rotation(M), M


def ego_motion(u0, u1, K, thresh=0.5):
    """Camera rotation R and translation direction t between two frames, from the essential matrix.
    Of the two rotations in the decomposition, the one closest to no rotation is kept (consecutive video frames
    cannot be 180 degrees apart); the sign of t is the one that puts most points in front of both cameras."""
    E, m = cv2.findEssentialMat(u0, u1, K, cv2.RANSAC, 0.999, thresh)
    if E is None or E.shape != (3, 3):
        return None
    m = m.ravel().astype(bool)
    R1, R2, t = cv2.decomposeEssentialMat(E)
    R = min((R1, R2), key=lambda R: np.linalg.norm(cv2.Rodrigues(R)[0]))
    best = None
    for s in (1, -1):
        P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P1 = K @ np.hstack([R, s * t])
        X = cv2.triangulatePoints(P0, P1, u0[m].T, u1[m].T)
        X = X[:3] / X[3]
        n = np.sum((X[2] > 0) & ((R @ X + s * t)[2] > 0))
        if best is None or n > best[0]:
            best = (n, (s * t).ravel())
    return R, best[1], m


def derotate(u0, u1, R, K):
    """Remove the rotational part of the flow: where each point would be after the rotation alone (H = K R K^-1),
    subtracted from where it is. What is left is the translational flow (parallax)."""
    pr = cv2.perspectiveTransform(u0.reshape(-1, 1, 2), K @ R @ np.linalg.inv(K)).reshape(-1, 2)
    return u1 - pr


# ------------------------------------------------------------------ 
# Video 1: person by background subtraction
# ------------------------------------------------------------------
class Person:
    """Person pixels in Video 1 by background subtraction (the camera is fixed). Background = median of the
    frames in which the person is off-screen (between leaving on the right and coming back)."""

    def __init__(self, v, t0=8.4, t1=9.7, blur=2.0, thresh=30, ymin=250):
        idx = range(v.index(t0), v.index(t1), 2)
        self.bg = np.median(np.stack([v.frame(i) for i in idx]), 0).astype(np.uint8)
        self.blur, self.thresh, self.ymin = blur, thresh, ymin
        self.bgb = cv2.GaussianBlur(self.bg, (0, 0), blur).astype(np.int16)

    def mask(self, frame):
        d = np.abs(cv2.GaussianBlur(frame, (0, 0), self.blur).astype(np.int16) - self.bgb).max(2)
        m = (d > self.thresh).astype(np.uint8)
        m[:self.ymin] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return None
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[k, cv2.CC_STAT_AREA] < 4000:
            return None
        out = lab == k
        # the head often separates from the body (dark hair against dark trees): add pieces stacked right above it
        x0, y0, w, h = st[k, :4]
        for j in range(1, n):
            if j == k or st[j, cv2.CC_STAT_AREA] < 300:
                continue
            xj, yj, wj, hj = st[j, :4]
            cxj = xj + wj / 2
            if x0 <= cxj <= x0 + w and yj + hj >= y0 - 0.15 * h and yj < y0 + 0.2 * h:
                out |= lab == j
        return out


def bbox(m):
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max(), ys.max()


def analyse_walk():
    """Speed across the frame. Pixel speed two ways (flow inside the silhouette; the silhouette's centroid, which
    does not use the flow), converted to m/s with the calibration and the measured 4.0 m. The person's feet are cut
    off by the bottom of the frame at 4 m, so their full height cannot be measured; instead the head top is used:
    with a level camera, cy - y_head = fy (H - h_cam) / Z. At the measured Z this gives H - h_cam (how far
    the head top is above the camera), which analyse_approach() then uses as a ruler that needs no flow."""
    v = C.Video("v1")
    K, dist = C.intrinsics()
    fx, fy, cy = K[0, 0], K[1, 1], K[1, 2]
    Z = v.cfg["measurements"]["walk_path_perpendicular_distance_m"]
    H = C.person_height_m()
    fps = 1 / np.median(np.diff(v.times))
    P = Person(v)
    rows, prev, prev_mask = [], None, None
    for i in range(0, v.index(13.4)):
        f = v.frame(i)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        m = P.mask(f)
        row = dict(frame=i, t=float(v.times[i]))
        if m is not None:
            x0, y0, x1, y1 = bbox(m)
            xc = float(np.mean(np.nonzero(m)[1]))
            c = undistort([[xc, y0]], K, dist)[0]
            row.update(x0=int(x0), y0=int(y0), x1=int(x1), y1=int(y1), cx=float(undistort([[xc, (y0 + y1) / 2]], K, dist)[0, 0]),
                       head_y=float(c[1]), visible_h_px=float(v.h - y0), area=int(m.sum()),
                       inside=bool(x0 > 2 and x1 < v.w - 3), feet_cut=bool(y1 >= v.h - 1))
            if prev is not None and prev_mask is not None:
                fl = farneback_full(prev, g)
                dx = fl[..., 0][prev_mask]
                row.update(flow_dx_median=float(np.median(dx)), flow_dx_p90=float(np.percentile(np.abs(dx), 90)),
                           flow_dy_median=float(np.median(fl[..., 1][prev_mask])))
        rows.append(row)
        prev, prev_mask = g, m
    write_rows(rows, "walk_frames.csv")

    def phase(t0, t1):
        rs = [r for r in rows if t0 <= r["t"] < t1 and r.get("inside") and "flow_dx_median" in r]
        t = np.array([r["t"] for r in rs]); cx = np.array([r["cx"] for r in rs])
        dx = np.array([r["flow_dx_median"] for r in rs])
        slope = np.polyfit(t, cx, 1)[0]                                  # px / s from the silhouette centroid
        px_s_flow = float(np.median(dx) * fps)
        head = float(np.median([r["head_y"] for r in rs]))
        return dict(t0=t0, t1=t1, n_frames=len(rs), direction="left to right" if slope > 0 else "right to left",
                    px_per_frame_flow_median=float(np.median(dx)), px_per_s_flow=px_s_flow, px_per_s_centroid=float(slope),
                    flow_vs_centroid_pct=float(100 * (abs(px_s_flow) / abs(slope) - 1)),
                    limbs_px_per_frame_p90=float(np.median([r["flow_dx_p90"] for r in rs])),
                    speed_flow=abs(px_s_flow) * Z / fx, speed_centroid=abs(slope) * Z / fx,
                    head_y_median=head, head_above_camera_m=float(Z * (cy - head) / fy),
                    sole_y_predicted=float(head + fy * H / Z), feet_cut_share=float(np.mean([r["feet_cut"] for r in rs])),
                    visible_h_px_median=float(np.median([r["visible_h_px"] for r in rs])),
                    distance_upper_bound_m=float(fy * H / np.median([r["visible_h_px"] for r in rs])))
    out, back = phase(0.8, 8.0), phase(10.4, 12.8)
    res = dict(fx=fx, fy=fy, cy=cy, Z_stated_m=Z, person_height_m=H, fps=float(fps), out=out, back=back,
               head_above_camera_m=float(np.mean([out["head_above_camera_m"], back["head_above_camera_m"]])),
               camera_height_m=float(H - np.mean([out["head_above_camera_m"], back["head_above_camera_m"]])),
               background_frames=[v.index(8.4), v.index(9.7)])
    C.save_json(res, os.path.join(OUTDIR, "walk.json"))
    print(f"walk: out {out['speed_flow']:.2f} m/s from flow ({out['speed_centroid']:.2f} from the silhouette centroid), "
          f"back {back['speed_flow']:.2f} m/s; head top {res['head_above_camera_m']:.3f} m above the camera "
          f"(camera {res['camera_height_m']:.2f} m up); soles predicted at y = {out['sole_y_predicted']:.0f} (frame ends at {v.h})")
    return res


def affine_divergence(flow, m, step=4):
    """Least-squares affine flow u = a0 + a1 x + a2 y, v = b0 + b1 x + b2 y over the mask; returns div = a1 + b2
    (per frame) and the curl b1 - a2."""
    ys, xs = np.nonzero(m[::step, ::step])
    ys, xs = ys * step, xs * step
    A = np.column_stack([np.ones(len(xs)), xs - xs.mean(), ys - ys.mean()])
    a, *_ = np.linalg.lstsq(A, flow[ys, xs, 0], rcond=None)
    b, *_ = np.linalg.lstsq(A, flow[ys, xs, 1], rcond=None)
    return a[1] + b[2], b[1] - a[2], (xs.mean() - a[0] * 0, ys.mean())


def analyse_approach():
    """Walking toward and away from the camera. Flow: the divergence of an affine fit to the flow on the person
    gives tau = 2 / div. Independent check without flow: the head top's height above the image center row,
    s = cy - y_head = fy (H - h_cam) / Z, so tau = s / (ds/dt) and Z = fy (H - h_cam) / s, with H - h_cam
    measured in analyse_walk() at the known 4.0 m."""
    v = C.Video("v1")
    K, dist = C.intrinsics()
    fy, cy = K[1, 1], K[1, 2]
    walk = json.load(open(os.path.join(OUTDIR, "walk.json")))
    dh = walk["head_above_camera_m"]
    P = Person(v, blur=4.0, thresh=35)
    seg = v.segment("approach_retreat")
    fps = 1 / np.median(np.diff(v.times))
    rows, prev, prev_m = [], None, None
    for i in range(v.index(seg["start"]), v.index(seg["end"])):
        f = v.frame(i)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        m = P.mask(f)
        row = dict(frame=i, t=float(v.times[i]))
        if m is not None:
            x0, y0, x1, y1 = bbox(m)
            xc = float(np.mean(np.nonzero(m)[1]))
            hy = undistort([[xc, y0]], K, dist)[0, 1]
            row.update(head_y=float(hy), head_in_frame=bool(y0 > P.ymin + 3), area=int(m.sum()))
            if prev is not None and prev_m is not None and m.sum() > 20000:
                fl = farneback_full(prev, g)
                # upper body only (swinging legs are not part of the rigid approach), eroded away from the outline
                # where the smoothed flow mixes with the still background
                both = cv2.erode((prev_m & m).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
                ys = np.nonzero(both)[0]
                if len(ys):
                    both[int(ys.min() + 0.55 * (ys.max() - ys.min())):] = False
                if both.sum() > 5000:
                    div, curl, _ = affine_divergence(fl, both)
                    row.update(div_per_frame=float(div), curl_per_frame=float(curl),
                               tau_flow_s=float(2 / (div * fps)) if abs(div) > 1e-6 else None)
        rows.append(row)
        prev, prev_m = g, m
    t = np.array([r["t"] for r in rows])
    sh = np.array([cy - r["head_y"] if r.get("head_in_frame") else np.nan for r in rows])
    # drop frames where the head top jumps (a piece of hair or background joining or leaving the silhouette)
    from scipy.ndimage import median_filter
    med = median_filter(np.nan_to_num(sh, nan=-1e6), 9, mode="nearest")
    sh[np.abs(sh - med) > 10] = np.nan
    ok = np.isfinite(sh) & (sh > 20)
    ss, ds = np.full_like(sh, np.nan), np.full_like(sh, np.nan)
    runs, start = [], None
    for k in range(len(ok) + 1):
        if k < len(ok) and ok[k]:
            start = k if start is None else start
        elif start is not None:
            runs.append((start, k)); start = None
    for a, b in runs:
        if b - a >= 15:
            ss[a:b] = savgol_filter(sh[a:b], 15, 2)
            ds[a:b] = savgol_filter(sh[a:b], 15, 2, deriv=1) * fps
    for k, r in enumerate(rows):
        if np.isfinite(ss[k]):
            Zk = fy * dh / ss[k]
            r.update(s_px=float(ss[k]), ds_dt=float(ds[k]), tau_head_s=float(ss[k] / ds[k]) if abs(ds[k]) > 1e-6 else None,
                     Z_head_m=float(Zk), speed_toward_head_m_s=float(Zk * ds[k] / ss[k]))
            if r.get("tau_flow_s"):
                r["speed_toward_flow_m_s"] = float(Zk / r["tau_flow_s"])
    write_rows(rows, "approach_frames.csv")
    sel = [r for r in rows if r.get("tau_flow_s") and r.get("tau_head_s") and abs(r["tau_head_s"]) < 8 and abs(r["tau_flow_s"]) < 30]
    tf = np.array([r["tau_flow_s"] for r in sel]); th = np.array([r["tau_head_s"] for r in sel])
    vf = np.array([r["speed_toward_flow_m_s"] for r in sel]); vh = np.array([r["speed_toward_head_m_s"] for r in sel])
    appr, retr = vh > 0.15, vh < -0.15
    Zs = np.array([r["Z_head_m"] for r in rows if r.get("Z_head_m")])
    res = dict(n_compared=int(len(sel)), corr_inverse_tau=float(np.corrcoef(1 / tf, 1 / th)[0, 1]),
               median_ratio_tau=float(np.median(tf / th)), sign_agreement=float(np.mean(np.sign(tf) == np.sign(th))),
               approach_speed_head_m_s=float(np.median(vh[appr])), approach_speed_flow_m_s=float(np.median(vf[appr])),
               retreat_speed_head_m_s=float(np.median(-vh[retr])), retreat_speed_flow_m_s=float(np.median(-vf[retr])),
               Z_range_m=[float(Zs.min()), float(Zs.max())],
               Z_end_m=float(np.median([r["Z_head_m"] for r in rows if r.get("Z_head_m") and r["t"] > seg["end"] - 0.7])),
               Z_end_stated_m=1.5, head_above_camera_m=dh, fps=float(fps),
               head_lost_s=[float(min(r["t"] for r in rows if r["t"] > 17 and not r.get("head_in_frame", False))),
                            float(max(r["t"] for r in rows if r["t"] < 25 and not r.get("head_in_frame", False)))])
    C.save_json(res, os.path.join(OUTDIR, "approach.json"))
    print(f"approach: {res['n_compared']} frames; tau flow / tau head median {res['median_ratio_tau']:.2f}, corr(1/tau) "
          f"{res['corr_inverse_tau']:.2f}, same sign {100 * res['sign_agreement']:.0f}%; toward {res['approach_speed_flow_m_s']:.2f} (flow) vs "
          f"{res['approach_speed_head_m_s']:.2f} m/s (head); away {res['retreat_speed_flow_m_s']:.2f} vs {res['retreat_speed_head_m_s']:.2f}; "
          f"ends at {res['Z_end_m']:.2f} m (stated 1.5)")
    return res


# ------------------------------------------------------------------ 
# Video 1: aperture problem on the checkerboard
# ------------------------------------------------------------------
def board_samples(cols, rows):
    """Board coordinates (in squares) of corners, edge midpoints and square centers, with the edge direction."""
    out = []
    for j in range(rows):
        for i in range(cols):
            out.append((i, j, "corner", (0, 0)))
    for j in range(rows):
        for i in range(cols - 1):
            out.append((i + 0.5, j, "edge", (1, 0)))
    for j in range(rows - 1):
        for i in range(cols):
            out.append((i, j + 0.5, "edge", (0, 1)))
    for j in range(rows - 1):
        for i in range(cols - 1):
            out.append((i + 0.5, j + 0.5, "blank", (0, 0)))
    return out


def analyse_aperture(window=15, step=3):
    v = C.Video("v1")
    cfg = v.cfg
    d = json.load(open(os.path.join(C.OUT, "calibration", "board_corners.json")))
    corners = {int(k): np.array(c) for k, c in d["corners"].items()}
    cols, rows_ = cfg["checkerboard"]["inner_cols"], cfg["checkerboard"]["inner_rows"]
    grid = np.mgrid[0:cols, 0:rows_].T.reshape(-1, 2).astype(np.float64)        # same order as the detector
    seg = v.segment("board_flat")
    S = board_samples(cols, rows_)
    bxy = np.array([[s[0], s[1]] for s in S])
    kind = np.array([s[2] for s in S])
    edir = np.array([s[3] for s in S], float)
    pairs = [i for i in sorted(corners) if i + 1 in corners and seg["start"] <= v.times[i] < seg["end"]][::step]
    rows = []
    for i in pairs:
        I, J = v.gray(i), v.gray(i + 1)
        Hb, _ = cv2.findHomography(grid, corners[i], 0)                  # board squares -> image t
        Ht, _ = cv2.findHomography(corners[i], corners[i + 1], 0)        # image t -> image t+1 (exact for the plane)
        p0 = cv2.perspectiveTransform(bxy.reshape(-1, 1, 2), Hb).reshape(-1, 2)
        truth = cv2.perspectiveTransform(p0.reshape(-1, 1, 2), Ht).reshape(-1, 2)
        ed = cv2.perspectiveTransform((bxy + 0.1 * edir).reshape(-1, 1, 2), Hb).reshape(-1, 2) - p0
        r = L.lk_pyramidal(I, J, p0, window=window)
        err = r["p1"] - truth
        for k in range(len(p0)):
            row = dict(frame=i, kind=kind[k], err_px=float(np.hypot(*err[k])), lam_min=float(r["lam_min"][k]),
                       lam_max=float(r["lam_max"][k]), status=r["status"][k], motion_px=float(np.hypot(*(truth[k] - p0[k]))))
            if kind[k] == "edge":
                e = ed[k] / np.linalg.norm(ed[k])
                row.update(err_along=float(abs(err[k] @ e)), err_across=float(abs(err[k] @ np.array([-e[1], e[0]]))))
            rows.append(row)
    write_rows(rows, "aperture_points.csv")
    res = dict(window=window, n_pairs=len(pairs), min_eig_threshold=L.MIN_EIG, square_px_median=None)
    sq = [np.median(np.linalg.norm(np.diff(corners[i].reshape(rows_, cols, 2), axis=1), axis=2)) for i in pairs]
    res["square_px_median"] = float(np.median(sq))
    for kd in ("corner", "edge", "blank"):
        rs = [r for r in rows if r["kind"] == kd]
        e = np.array([r["err_px"] for r in rs])
        e = e[np.isfinite(e)]
        res[kd] = dict(n=len(rs), err_median=float(np.median(e)), err_p90=float(np.percentile(e, 90)),
                       lam_min_median=float(np.median([r["lam_min"] for r in rs])),
                       lam_max_median=float(np.median([r["lam_max"] for r in rs])),
                       share_flagged=float(np.mean([r["status"] != "ok" for r in rs])),
                       err_median_unflagged=float(np.median([r["err_px"] for r in rs if r["status"] == "ok"])) if any(r["status"] == "ok" for r in rs) else None)
        if kd == "edge":
            res[kd].update(err_along_median=float(np.median([r["err_along"] for r in rs])),
                           err_across_median=float(np.median([r["err_across"] for r in rs])))
    C.save_json(res, os.path.join(OUTDIR, "aperture.json"))
    print(f"aperture: corner {res['corner']['err_median']:.3f} px, edge {res['edge']['err_median']:.2f} px "
          f"(across {res['edge']['err_across_median']:.3f}, along {res['edge']['err_along_median']:.2f}), blank {res['blank']['err_median']:.2f} px")
    return res


# ------------------------------------------------------------------ 
# Video 2: rotation (turn and pan)
# ------------------------------------------------------------------
def analyse_rotation(gap_f=10):
    v = C.Video("v2")
    K, dist = C.intrinsics()
    segs = {"turn": (14.0, 21.5), "pan": (38.0, 52.7), "forward": (1.0, 14.0), "sideways": (21.5, 38.0)}
    rows = []
    for name, (t0, t1) in segs.items():
        a, b = v.index(t0), v.index(t1)
        step = 1 if name in ("turn", "pan") else 6
        prev = None
        for i in range(a, b, step):
            I, J = v.gray(i), v.gray(i + 1)
            p0, p1 = track_features(I, J, n=800)
            if len(p0) < 30:
                continue
            u0, u1 = undistort(p0, K, dist), undistort(p1, K, dist)
            Hm, inl = cv2.findHomography(u0, u1, cv2.RANSAC, 1.0)
            if Hm is None:
                continue
            R, _ = rotation_from_h(Hm, K)
            res_all = np.linalg.norm(cv2.perspectiveTransform(u0.reshape(-1, 1, 2), Hm).reshape(-1, 2) - u1, axis=1)
            rv = cv2.Rodrigues(R)[0].ravel()
            rows.append(dict(segment=name, frame=i, t=float(v.times[i]), n=len(p0), inlier_share=float(inl.mean()),
                             h_resid_median=float(np.median(res_all)), h_resid_p90=float(np.percentile(res_all, 90)),
                             flow_median=float(np.median(np.linalg.norm(u1 - u0, axis=1))),
                             rx_deg=float(np.degrees(rv[0])), ry_deg=float(np.degrees(rv[1])), rz_deg=float(np.degrees(rv[2]))))
    write_rows(rows, "rotation_pairs.csv")
    res = {}
    for name in ("turn", "pan"):
        rs = [r for r in rows if r["segment"] == name]
        # total rotation: compose the frame-to-frame rotations
        Rt = np.eye(3)
        for r in rs:
            Rt = cv2.Rodrigues(np.radians([r["rx_deg"], r["ry_deg"], r["rz_deg"]]))[0] @ Rt
        yaw = np.array([r["ry_deg"] for r in rs])
        moving = np.abs(yaw) > 0.05
        tt = np.array([r["t"] for r in rs])
        res[name] = dict(total_angle_deg=float(np.degrees(np.linalg.norm(cv2.Rodrigues(Rt)[0]))),
                         total_yaw_deg=float(np.sum(yaw)), axis=(cv2.Rodrigues(Rt)[0].ravel() / max(np.linalg.norm(cv2.Rodrigues(Rt)[0]), 1e-12)).tolist(),
                         moving_from_s=float(tt[moving].min()) if moving.any() else None,
                         moving_to_s=float(tt[moving].max()) if moving.any() else None,
                         peak_deg_per_s=float(np.max(np.abs(yaw)) / np.median(np.diff(v.times))),
                         h_resid_median=float(np.median([r["h_resid_median"] for r in rs])))
    for name in ("forward", "sideways"):
        rs = [r for r in rows if r["segment"] == name]
        res[name] = dict(h_resid_median=float(np.median([r["h_resid_median"] for r in rs])),
                         h_resid_p90=float(np.median([r["h_resid_p90"] for r in rs])), n_pairs=len(rs))
    res["pan"]["h_resid_p90"] = float(np.median([r["h_resid_p90"] for r in rows if r["segment"] == "pan"]))
    # self-calibration of the focal length from the pan: f such that K^-1 H K is a rotation
    pan = res["pan"]
    a, b = v.index(pan["moving_from_s"] + 0.3), v.index(pan["moving_to_s"] - 0.3)
    Hs = []
    for i in range(a, b - gap_f, 6):
        I, J = v.gray(i), v.gray(i + gap_f)
        p0, p1 = track_features(I, J, n=800, levels=4)
        if len(p0) < 50:
            continue
        u0, u1 = undistort(p0, K, dist), undistort(p1, K, dist)
        Hm, inl = cv2.findHomography(u0, u1, cv2.RANSAC, 1.0)
        if Hm is not None and inl.mean() > 0.5:
            Hs.append(Hm)
    fs = np.linspace(900, 2600, 1701)

    def cost(f, H):
        Kf = np.array([[f, 0, K[0, 2]], [0, f, K[1, 2]], [0, 0, 1]])
        M = np.linalg.inv(Kf) @ H @ Kf
        M = M / np.cbrt(np.linalg.det(M))
        return np.linalg.norm(M @ M.T - np.eye(3))
    per = [fs[np.argmin([cost(f, H) for f in fs])] for H in Hs]
    tot = [sum(cost(f, H) for H in Hs) for f in fs]
    res["self_calibration"] = dict(gap_frames=gap_f, n_pairs=len(Hs), f_joint=float(fs[int(np.argmin(tot))]),
                                   f_per_pair_median=float(np.median(per)), f_per_pair_q25=float(np.percentile(per, 25)),
                                   f_per_pair_q75=float(np.percentile(per, 75)), f_checkerboard=float(K[0, 0]),
                                   cost_curve=dict(f=fs[::20].tolist(), cost=(np.array(tot)[::20] / len(Hs)).tolist()))
    res["stated_angles_deg"] = dict(turn=v.cfg["measurements"]["turn_angle_deg"], pan=v.cfg["measurements"]["pan_angle_deg"])
    C.save_json(res, os.path.join(OUTDIR, "rotation.json"))
    print(f"rotation: turn {res['turn']['total_angle_deg']:.1f} deg, pan {res['pan']['total_angle_deg']:.1f} deg (stated 90); "
          f"homography residual pan {res['pan']['h_resid_median']:.2f} px vs sideways walk {res['sideways']['h_resid_median']:.2f} px; "
          f"f from pan {res['self_calibration']['f_joint']:.0f} vs checkerboard {K[0, 0]:.0f}")
    return res


# ------------------------------------------------------------------ 
# Video 2: focus of expansion
# ------------------------------------------------------------------
def analyse_foe(gap=5, step=10):
    v = C.Video("v2")
    K, dist = C.intrinsics()
    seg = v.segment("forward")
    rows = []
    for i in range(v.index(seg["start"] + 0.5), v.index(seg["end"] - 0.5), step):
        I, J = v.gray(i), v.gray(i + gap)
        p0, p1 = track_features(I, J, n=1500)
        if len(p0) < 50:
            continue
        u0, u1 = undistort(p0, K, dist), undistort(p1, K, dist)
        em = ego_motion(u0, u1, K)
        if em is None:
            continue
        R, t, m = em
        c = -R.T @ t                      # OpenCV's t moves the points (X1 = R X0 + t); the camera moves by -R^T t
        row = dict(frame=i, t=float(v.times[i]), tx=float(c[0]), ty=float(c[1]), tz=float(c[2]),
                   rot_deg=float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))), inliers=float(m.mean()))
        if c[2] > 0.5:
            foe = K @ (c / c[2])
            par = derotate(u0, u1, R, K)
            radial = u0 - foe[:2]
            big = np.linalg.norm(par, axis=1) > 0.5
            cosang = np.sum(par[big] * radial[big], 1) / (np.linalg.norm(par[big], axis=1) * np.linalg.norm(radial[big], axis=1))
            raw = u1 - u0
            cos_raw = np.sum(raw[big] * radial[big], 1) / (np.linalg.norm(raw[big], axis=1) * np.linalg.norm(radial[big], axis=1))
            row.update(foe_x=float(foe[0]), foe_y=float(foe[1]), radial_cos_median=float(np.median(cosang)),
                       radial_cos_raw_median=float(np.median(cos_raw)), share_outward=float(np.mean(cosang > 0.9)))
        rows.append(row)
    write_rows(rows, "foe_pairs.csv")
    f = [r for r in rows if "foe_x" in r]
    fx_, fy_ = np.array([r["foe_x"] for r in f]), np.array([r["foe_y"] for r in f])
    res = dict(gap_frames=gap, n_pairs=len(rows), n_forward=len(f), foe_x_median=float(np.median(fx_)), foe_y_median=float(np.median(fy_)),
               foe_x_iqr=[float(np.percentile(fx_, 25)), float(np.percentile(fx_, 75))],
               foe_y_iqr=[float(np.percentile(fy_, 25)), float(np.percentile(fy_, 75))],
               image_centre=[float(K[0, 2]), float(K[1, 2])],
               radial_cos_median=float(np.median([r["radial_cos_median"] for r in f])),
               radial_cos_raw_median=float(np.median([r["radial_cos_raw_median"] for r in f])),
               rot_deg_per_pair_median=float(np.median([r["rot_deg"] for r in rows])),
               heading_deg=[float(np.degrees(np.arctan((np.median(fx_) - K[0, 2]) / K[0, 0]))),
                            float(np.degrees(np.arctan((np.median(fy_) - K[1, 2]) / K[1, 1])))])
    # example pair nearest the median FOE (a typical case), for the figure
    ex = min(f, key=lambda r: np.hypot(r["foe_x"] - res["foe_x_median"], r["foe_y"] - res["foe_y_median"]))
    res["example_frame"] = ex["frame"]
    C.save_json(res, os.path.join(OUTDIR, "foe.json"))
    print(f"foe: median ({res['foe_x_median']:.0f}, {res['foe_y_median']:.0f}) px, heading {res['heading_deg'][0]:+.1f} deg; "
          f"de-rotated flow points away from it (median cos {res['radial_cos_median']:.3f}, raw {res['radial_cos_raw_median']:.3f})")
    return res


# ------------------------------------------------------------------ 
# Video 2: parallax vs measured depth
# ------------------------------------------------------------------
def analyse_parallax():
    cfg = json.load(open(os.path.join(C.DATA, "parallax_rois.json")))
    v = C.Video(cfg["video"])
    K, dist = C.intrinsics()
    i0 = v.index(cfg["time_s"])
    I = v.gray(i0)
    p0 = cv2.goodFeaturesToTrack(I.astype(np.uint8), 4000, 0.005, 7).reshape(-1, 2).astype(np.float64)
    objs = cfg["objects"]
    member = np.full(len(p0), -1)
    for k, o in enumerate(objs):
        x1, y1, x2, y2 = o["box"]
        member[(p0[:, 0] >= x1) & (p0[:, 0] < x2) & (p0[:, 1] >= y1) & (p0[:, 1] < y2) & (member < 0)] = k
    per_gap = []
    for g in cfg["frame_gaps"]:
        J = v.gray(i0 + g)
        r = L.lk_pyramidal(I, J, p0)
        ok = r["status"] == "ok"
        u0, u1 = undistort(p0[ok], K, dist), undistort(r["p1"][ok], K, dist)
        R, t, m = ego_motion(u0, u1, K)
        par = derotate(u0, u1, R, K)
        # parallax along the direction of travel in the image (the x-axis for a sideways walk)
        tdir = t[:2] / np.linalg.norm(t[:2])
        s = par @ tdir
        mem = member[ok]
        med = {o["name"]: float(np.median(s[mem == k])) for k, o in enumerate(objs)}
        per_gap.append(dict(gap=g, t=t.tolist(), rot_deg=float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))),
                            n=int(ok.sum()), median_parallax=med,
                            n_per_object={o["name"]: int(np.sum(mem == k)) for k, o in enumerate(objs)}))
    ref = next(o for o in objs if o["role"] == "reference")
    test = [o for o in objs if o["role"] == "test"]
    far = next(o for o in objs if o["role"] == "far")
    preds = []
    for zf in cfg["far_depth_m"]:
        for o in test:
            vals = []
            for pg in per_gap:
                pr, pt, pf = (pg["median_parallax"][x["name"]] for x in (ref, o, far))
                # s_i = a + b / Z_i: the far layer fixes a (given its depth), the reference fixes b
                # b = (pr - pf) / (1/Zr - 1/Zf);  Z_test = 1 / ((pt - pf) / b + 1/Zf)
                b = (pr - pf) / (1 / ref["depth_m"] - 1 / zf)
                vals.append(1 / ((pt - pf) / b + 1 / zf))
            preds.append(dict(object=o["name"], far_depth_assumed_m=zf, predicted_depth_m=float(np.median(vals)),
                              per_gap=[float(x) for x in vals], measured_depth_m=o["depth_m"]))
    ratios = [(pg["median_parallax"][ref["name"]] - pg["median_parallax"][far["name"]]) /
              (pg["median_parallax"][test[0]["name"]] - pg["median_parallax"][far["name"]]) for pg in per_gap]
    res = dict(frame=i0, time_s=cfg["time_s"], objects=objs, per_gap=per_gap, predictions=preds,
               inverse_depth_ratio_measured=float(np.median(ratios)),
               inverse_depth_ratio_expected=test[0]["depth_m"] / ref["depth_m"],
               identification_note=cfg["_about"])
    C.save_json(res, os.path.join(OUTDIR, "parallax.json"))
    for p in preds:
        print(f"parallax: {p['object']}: predicted {p['predicted_depth_m']:.2f} m (far layer at {p['far_depth_assumed_m']:g} m), measured {p['measured_depth_m']} m")
    return res


PARTS = dict(walk=analyse_walk, approach=analyse_approach, aperture=analyse_aperture, rotation=analyse_rotation,
             foe=analyse_foe, parallax=analyse_parallax)


def main():
    ap = argparse.ArgumentParser(description="Measurements from the optical flow of both videos.")
    ap.add_argument("--only", nargs="+", choices=list(PARTS), help="run only these parts")
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    for name in a.only or PARTS:
        PARTS[name]()


if __name__ == "__main__":
    main()
