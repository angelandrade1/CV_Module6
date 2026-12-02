"""
README
------
Purpose
    The assignment: "pick two consecutive frames from each of the videos and validate the theoretical result of
    tracking with actual pixel locations". The theoretical result is the Lucas-Kanade solution derived in the
    PDF report and implemented in lk_track.py. The actual
    locations come from methods that do not use the optical-flow equations:

    Video 1  With checkerboard. Its 54 inner corners are found independently in frame t and in frame t+1
             (findChessboardCorners + cornerSubPix). Each corner of frame t is tracked into
             frame t+1 and compared with the corner found there.
               - every consecutive pair in which the board was found in both frames (1,198 pairs, 64,692 corners)
               - three named pairs picked by their motion (10th, 50th and 90th percentile), shown in figures
               - four solvers compared: the single linear step (the textbook two-frame set-up), the iteration
                 without a pyramid, the pyramidal iteration, and OpenCV's calcOpticalFlowPyrLK
             How good the "actual" corners are is measured too: the board is flat, so its corners in t and t+1
             are related exactly by a homography; the residual of that fit (median RMS 0.106 px per pair) is an
             upper bound on the noise of the reference.
    Video 2  No checkerboard. Actual positions by normalized cross-correlation template matching: a 21 x 21 patch
             of frame t is compared with every position in a search area of frame t+1 and the best match is
             refined to sub-pixel accuracy with a parabola through the correlation peak. This is a
             search, not a gradient method, so it does not share Lucas-Kanade's assumptions. For the pan pair
             (camera rotation only) a homography through the matches gives a second, smoother reference.

    Four frame pairs are also exported (frames as PNG and JPG + metadata) to output/demo/. They were made for the
    course web app's interactive check (not part of this repository); lk_track.py --image1/--image2 can use them.

Usage
    python two_frame_validation.py

Inputs   data/videos/*.mov, output/calibration/board_corners.json, output/calibration/video_calibration.json,
         output/flow/v1_flow_stats.csv, output/flow/v2_flow_stats.csv
Outputs  output/tracking/board_all_pairs.csv     one row per corner per pair (errors of each solver)
         output/tracking/board_pairs.csv         one row per pair (motion, homography residual, median errors)
         output/tracking/board_pairs.json        the three named pairs, every corner
         output/tracking/v2_pairs.json           the Video 2 pairs, every point, both references
         output/tracking/summary.json            all headline numbers
         output/demo/<pair>/{t.png, t1.png, t.jpg, t1.jpg, meta.json}   the four exported frame pairs

Requirements: numpy, opencv-python; ffprobe (part of ffmpeg) on the PATH
"""
import csv
import json
import os

import cv2
import numpy as np

import lk_track as L
import m6_common as C

OUTDIR = os.path.join(C.OUT, "tracking")
DEMO = os.path.join(C.OUT, "demo")
CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, L.MAX_ITER, L.EPS)


# ------------------------------------------------------------------
# independent reference: NCC template matching
# ------------------------------------------------------------------
def ncc_match(I, J, p, guess=(0.0, 0.0), half=10, search=12):
    """Position in J of the (2 half + 1)^2 patch of I centered at p, by normalized cross-correlation over a
    window of +-search px around p + guess, refined with a 1-D parabola through the peak in x and in y:
        offset = (c[-1] - c[+1]) / (2 (c[-1] - 2 c[0] + c[+1]))
    The patch is cut at a sub-pixel position with bilinear interpolation. Returns (x, y, peak score)."""
    x, y = p
    ox, oy = np.mgrid[-half:half + 1, -half:half + 1][::-1]
    T = L.bilinear(I, x + ox, y + oy).astype(np.float32)
    cx, cy = x + guess[0], y + guess[1]
    r = half + search
    x0, y0 = int(round(cx)) - r, int(round(cy)) - r
    if x0 < 0 or y0 < 0 or x0 + 2 * r + 1 > J.shape[1] or y0 + 2 * r + 1 > J.shape[0]:
        return np.nan, np.nan, np.nan
    S = np.asarray(J[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1], np.float32)
    R = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(R)
    dx = dy = 0.0
    if 0 < mx < R.shape[1] - 1:
        a, b, c = R[my, mx - 1], R[my, mx], R[my, mx + 1]
        den = a - 2 * b + c
        dx = 0.5 * (a - c) / den if den < 0 else 0.0
    if 0 < my < R.shape[0] - 1:
        a, b, c = R[my - 1, mx], R[my, mx], R[my + 1, mx]
        den = a - 2 * b + c
        dy = 0.5 * (a - c) / den if den < 0 else 0.0
    # center of the best window in J; the template was centered on the (sub-pixel) point x, y
    return x0 + mx + dx + half, y0 + my + dy + half, float(score)


def ncc_track(I, J, pts, guesses, **kw):
    out = np.array([ncc_match(I, J, p, g, **kw) for p, g in zip(pts, guesses)])
    return out[:, :2], out[:, 2]


# ------------------------------------------------------------------ 
# Video 1: checkerboard
# ------------------------------------------------------------------
def board_pairs():
    v = C.Video("v1")
    d = json.load(open(os.path.join(C.OUT, "calibration", "board_corners.json")))
    corners = {int(k): np.array(c) for k, c in d["corners"].items()}
    pairs = [i for i in sorted(corners) if i + 1 in corners]
    return v, corners, pairs


def solve_all(I, J, p0):
    s = L.lk_single_step(I, J, p0)
    it = L.lk_iterative(I, J, p0)
    py = L.lk_pyramidal(I, J, p0)
    cv, st, _ = cv2.calcOpticalFlowPyrLK(I.astype(np.uint8), J.astype(np.uint8), p0.astype(np.float32), None,
                                         winSize=(L.WINDOW, L.WINDOW), maxLevel=L.LEVELS, criteria=CRIT)
    return dict(single=p0 + s["d"], iterative=p0 + it["d"], pyramidal=py["p1"], opencv=cv.reshape(-1, 2)), py


def validate_board():
    v, corners, pairs = board_pairs()
    rows, per_pair = [], []
    for i in pairs:
        I, J = v.gray(i), v.gray(i + 1)
        p0, truth = corners[i], corners[i + 1]
        sol, py = solve_all(I, J, p0)
        Hm, _ = cv2.findHomography(p0, truth, 0)
        hres = np.linalg.norm(cv2.perspectiveTransform(p0.reshape(-1, 1, 2), Hm).reshape(-1, 2) - truth, axis=1)
        motion = np.linalg.norm(truth - p0, axis=1)
        errs = {k: np.linalg.norm(p - truth, axis=1) for k, p in sol.items()}
        per_pair.append(dict(frame=i, t=float(v.times[i]), motion_px=float(np.mean(motion)), hom_resid_rms=float(np.sqrt(np.mean(hres ** 2))),
                             **{f"err_{k}_median": float(np.nanmedian(e)) for k, e in errs.items()},
                             err_pyramidal_max=float(np.nanmax(errs["pyramidal"]))))
        for c in range(len(p0)):
            rows.append(dict(frame=i, corner=c, motion_px=float(motion[c]), lam_min=float(py["lam_min"][c]),
                             status=py["status"][c], iterations=int(py["iterations"][c]),
                             **{f"err_{k}": float(errs[k][c]) for k in errs},
                             dx_err=float(sol["pyramidal"][c, 0] - truth[c, 0]), dy_err=float(sol["pyramidal"][c, 1] - truth[c, 1])))
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, "board_all_pairs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUTDIR, "board_pairs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_pair[0])); w.writeheader(); w.writerows(per_pair)
    return v, corners, rows, per_pair


def board_summary(rows, per_pair):
    def stat(key, sel=None):
        e = np.array([r[key] for r in rows if sel is None or sel(r)], float)
        e = e[np.isfinite(e)]
        return dict(n=int(len(e)), median=float(np.median(e)), p90=float(np.percentile(e, 90)), p99=float(np.percentile(e, 99)),
                    max=float(e.max()), share_below_0_1=float(np.mean(e < 0.1)), share_below_0_25=float(np.mean(e < 0.25)),
                    share_over_1=float(np.mean(e > 1.0)))
    out = dict(n_pairs=len(per_pair), n_corners=len(rows),
               motion=dict(median=float(np.median([r["motion_px"] for r in rows])), p90=float(np.percentile([r["motion_px"] for r in rows], 90)),
                           max=float(np.max([r["motion_px"] for r in rows]))),
               reference_noise_px=float(np.median([p["hom_resid_rms"] for p in per_pair])),
               solvers={k: stat(f"err_{k}") for k in ("single", "iterative", "pyramidal", "opencv")},
               mine_vs_opencv_median_px=None)
    bins = [(0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8), (8, 100)]
    out["by_motion"] = [dict(lo=a, hi=b, **{k: stat(f"err_{k}", lambda r, a=a, b=b: a <= r["motion_px"] < b)["median"]
                                           for k in ("single", "iterative", "pyramidal", "opencv")},
                             n=int(sum(1 for r in rows if a <= r["motion_px"] < b))) for a, b in bins
                        if any(a <= r["motion_px"] < b for r in rows)]
    bad = [r for r in rows if r["err_pyramidal"] > 1.0]
    out["failures"] = dict(n=len(bad), frames=sorted({r["frame"] for r in bad}),
                           corners=[(r["frame"], r["corner"], round(r["err_pyramidal"], 2), round(r["motion_px"], 2)) for r in bad][:40])
    return out


def pick_by_percentile(per_pair, seg, v, qs=(0.1, 0.5, 0.9)):
    """Typical pairs: the board-flat pairs at the 10th, 50th and 90th percentile of corner motion."""
    rs = sorted([p for p in per_pair if seg["start"] <= p["t"] < seg["end"]], key=lambda p: p["motion_px"])
    return [(q, rs[min(len(rs) - 1, int(q * (len(rs) - 1)))]) for q in qs]


# ------------------------------------------------------------------
# Video 2
# ------------------------------------------------------------------
def v2_pair_frames():
    """Two consecutive frames from the pan (median flow of the pan) and from the sideways walk (median)."""
    v = C.Video("v2")
    stats = list(csv.DictReader(open(os.path.join(C.OUT, "flow", "v2_flow_stats.csv"))))
    out = {}
    for name, (t0, t1) in (("pan", (40.0, 50.0)), ("sideways", (22.0, 37.0))):
        rs = sorted([r for r in stats if t0 <= float(r["t"]) < t1], key=lambda r: float(r["median_px"]))
        out[name] = int(rs[len(rs) // 2]["frame"])
    return v, out


def validate_v2(K, dist):
    v, frames = v2_pair_frames()
    res = {}
    for name, i in frames.items():
        I, J = v.gray(i), v.gray(i + 1)
        p0 = cv2.goodFeaturesToTrack(I.astype(np.uint8), 400, 0.01, 30).reshape(-1, 2).astype(np.float64)
        sol, py = solve_all(I, J, p0)
        guess = sol["opencv"] - p0
        guess[~np.isfinite(guess).all(1)] = 0
        truth, score = ncc_track(I, J, p0, np.round(guess))
        good = np.isfinite(truth).all(1) & (score > 0.9)
        entry = dict(frame=i, t=float(v.times[i]), n_points=int(len(p0)), n_reference=int(good.sum()),
                     motion_median_px=float(np.median(np.linalg.norm(truth[good] - p0[good], axis=1))),
                     points=[dict(p0=p0[k].round(3).tolist(), ncc=truth[k].round(3).tolist(), score=round(float(score[k]), 4),
                                  **{s: sol[s][k].round(3).tolist() for s in sol}, status=py["status"][k],
                                  lam_min=round(float(py["lam_min"][k]), 2)) for k in range(len(p0))])
        for s in sol:
            e = np.linalg.norm(sol[s][good] - truth[good], axis=1)
            entry[f"err_{s}"] = dict(median=float(np.nanmedian(e)), p90=float(np.nanpercentile(e, 90)), max=float(np.nanmax(e)))
        if name == "pan":
            Hm, inl = cv2.findHomography(p0[good], truth[good], cv2.RANSAC, 0.5)
            hp = cv2.perspectiveTransform(p0.reshape(-1, 1, 2), Hm).reshape(-1, 2)
            e = np.linalg.norm(sol["pyramidal"][good] - hp[good], axis=1)
            entry["homography_reference"] = dict(inliers=float(inl.mean()), err_pyramidal_median=float(np.median(e)),
                                                 err_pyramidal_p90=float(np.percentile(e, 90)),
                                                 ncc_vs_homography_median=float(np.median(np.linalg.norm(truth[good] - hp[good], axis=1))))
            entry["H"] = Hm.tolist()
        res[name] = entry
    json.dump(res, open(os.path.join(OUTDIR, "v2_pairs.json"), "w"), indent=1)
    return v, frames, res


# ------------------------------------------------------------------
# export for the web demo
# ------------------------------------------------------------------
def export_pair(v, i, name, extra):
    d = os.path.join(DEMO, name)
    os.makedirs(d, exist_ok=True)
    for k, j in (("t", i), ("t1", i + 1)):
        f = v.frame(j)
        cv2.imwrite(os.path.join(d, f"{k}.png"), cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), [cv2.IMWRITE_PNG_COMPRESSION, 9])
        cv2.imwrite(os.path.join(d, f"{k}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 88])
    meta = dict(video=v.id, frame=i, t=float(v.times[i]), width=v.w, height=v.h, **extra)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    K, dist = C.intrinsics()
    v1, corners, rows, per_pair = validate_board()
    summ = dict(board=board_summary(rows, per_pair))
    seg = v1.segment("board_flat")
    named = []
    for q, p in pick_by_percentile(per_pair, seg, v1):
        i = p["frame"]
        I, J = v1.gray(i), v1.gray(i + 1)
        sol, py = solve_all(I, J, corners[i])
        named.append(dict(percentile=int(q * 100), frame=i, t=p["t"], motion_px=p["motion_px"],
                          p0=corners[i].round(3).tolist(), actual=corners[i + 1].round(3).tolist(),
                          **{s: sol[s].round(3).tolist() for s in sol},
                          lam_min=py["lam_min"].round(2).tolist(), iterations=py["iterations"].tolist(),
                          err={s: float(np.median(np.linalg.norm(sol[s] - corners[i + 1], axis=1))) for s in sol}))
    json.dump(named, open(os.path.join(OUTDIR, "board_pairs.json"), "w"), indent=1)
    summ["board"]["named_pairs"] = [{k: n[k] for k in ("percentile", "frame", "t", "motion_px", "err")} for n in named]
    v2, frames, r2 = validate_v2(K, dist)
    summ["v2"] = {k: {kk: vv for kk, vv in e.items() if kk not in ("points", "H")} for k, e in r2.items()}
    C.save_json(summ, os.path.join(OUTDIR, "summary.json"))

    # demo pairs: board (median), walk (median flow), pan and sideways
    med = next(n for n in named if n["percentile"] == 50)
    export_pair(v1, med["frame"], "v1_board", dict(label="Video 1, checkerboard (median motion)", corners_t=med["p0"], corners_t1=med["actual"]))
    walk = [r for r in csv.DictReader(open(os.path.join(C.OUT, "flow", "v1_flow_stats.csv"))) if 1.0 <= float(r["t"]) < 7.5]
    wi = int(sorted(walk, key=lambda r: float(r["p95_px"]))[len(walk) // 2]["frame"])
    export_pair(v1, wi, "v1_walk", dict(label="Video 1, walking across"))
    export_pair(v2, frames["pan"], "v2_pan", dict(label="Video 2, panning (rotation only)", H=r2["pan"]["H"]))
    export_pair(v2, frames["sideways"], "v2_sideways", dict(label="Video 2, walking sideways (parallax)"))

    b = summ["board"]
    print(f"board: {b['n_pairs']} pairs, {b['n_corners']} corners, motion median {b['motion']['median']:.2f} px; "
          f"reference noise {b['reference_noise_px']:.3f} px")
    for s, e in b["solvers"].items():
        print(f"  {s:10s} median {e['median']:.3f} px  p90 {e['p90']:.3f}  >1 px {100 * e['share_over_1']:.2f}%")
    for k, e in summ["v2"].items():
        print(f"v2 {k}: frame {e['frame']}, motion {e['motion_median_px']:.2f} px, pyramidal vs NCC median {e['err_pyramidal']['median']:.3f} px"
              + (f", vs homography {e['homography_reference']['err_pyramidal_median']:.3f}" if "homography_reference" in e else ""))


if __name__ == "__main__":
    main()
