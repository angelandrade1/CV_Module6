"""
README
------
Purpose
    Runs (or reuses) every Module 6 experiment and writes output/validation/summary.json plus every figure.
    The report takes its numbers from summary.json.

    Step 1  calibrate_video.py      video-mode intrinsics from the tilted checkerboard
    Step 2  flow_video.py           dense + Lucas-Kanade flow of both videos as H.264 MP4, per-frame statistics
    Step 3  analyze_flow.py         what the flow shows: speed, time to contact, aperture problem, focus of
                                    expansion, rotation angle and focal length, parallax vs measured depth
    Step 4  two_frame_validation.py tracking validated against actual pixel locations
    Step 5  partB/sfm.py            Part B: structure from motion of the cereal box from four photos
    Step 6  this script             summary.json, segment table, figures (Part B's from partB/figures.py)

Usage
    python validate.py                 # run every step that has no output yet, then the summary and figures
    python validate.py --rerun         # run every step again (about 13 minutes on an Apple M4 Pro); the board
                                       # corners are reused unless you run calibrate_video.py --redetect
    python validate.py --figures-only  # summary and figures from the saved outputs
    The two original videos are not in the repository (see data/README.md). Without them in data/videos/,
    steps 1-4 are skipped (their outputs are committed), the summary takes the videos' length and size from the
    saved summary.json, and the six figures that show video frames are kept as saved (fig_flow_frames,
    fig_aperture, fig_foe, fig_parallax, fig_tracking_pairs, fig_v2_pairs). Everything else is rebuilt.

Inputs   data/recordings.json, data/parallax_rois.json, data/references.json, data/partB/*,
         data/videos/*.mov (optional, see above)
Outputs  output/validation/summary.json, segments.csv, fig_*.png, chart_*.png

Requirements: numpy, opencv-python, matplotlib, scipy, Pillow; ffmpeg only with the videos
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np

import m6_common as C
from m6_common import AQUA, AXIS, BLUE, GRID, INK, INK2, MUTED, ORANGE, SURFACE

OUT = os.path.join(C.OUT, "validation")
A = os.path.join(C.OUT, "analysis")
T = os.path.join(C.OUT, "tracking")
STEPS = [("calibrate_video.py", os.path.join(C.OUT, "calibration", "video_calibration.json")),
         ("flow_video.py", os.path.join(C.OUT, "flow", "v2_flow_stats.csv")),
         ("analyze_flow.py", os.path.join(A, "parallax.json")),
         ("two_frame_validation.py", os.path.join(T, "summary.json")),
         (os.path.join("partB", "sfm.py"), os.path.join(C.OUT, "partB", "sfm.json"))]
VIDEO_STEPS = ("calibrate_video.py", "flow_video.py", "analyze_flow.py", "two_frame_validation.py")
# figures that show frames of the videos: without the videos the saved PNGs are kept
FRAME_FIGURES = ("fig_flow_frames", "fig_aperture", "fig_foe", "fig_parallax", "fig_tracking_pairs", "fig_v2_pairs")


def have_videos():
    return all(os.path.exists(os.path.join(C.DATA, C.recordings()["videos"][vid]["file"])) for vid in ("v1", "v2"))


def load(path):
    return json.load(open(path))


def rows(path):
    return list(csv.DictReader(open(path)))


def f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else np.nan


# ------------------------------------------------------------------
# summary
# ------------------------------------------------------------------
def segment_table():
    out = []
    for vid in ("v1", "v2"):
        cfg = C.recordings()["videos"][vid]
        st = rows(os.path.join(C.OUT, "flow", f"{vid}_flow_stats.csv"))
        for s in cfg["segments"]:
            rs = [r for r in st if s["start"] <= float(r["t"]) < s["end"]]
            out.append(dict(video=vid, segment=s["id"], label=s["label"], start=s["start"], end=s["end"], frames=len(rs),
                            median_px=float(np.median([f(r, "median_px") for r in rs])),
                            p95_px=float(np.median([f(r, "p95_px") for r in rs])),
                            dx_px=float(np.median([f(r, "median_dx") for r in rs])),
                            dy_px=float(np.median([f(r, "median_dy") for r in rs])),
                            moving_share=float(np.median([f(r, "moving_share") for r in rs])),
                            aperture_share=float(np.median([f(r, "aperture_share") for r in rs]))))
    with open(os.path.join(OUT, "segments.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    return out


def video_info():
    """Frame count, length, size of each original video and of its flow renders. Without a video, the facts
    about the original file are taken from the saved summary.json (written when the video was there)."""
    info = {}
    for vid in ("v1", "v2"):
        cfg = C.recordings()["videos"][vid]
        if os.path.exists(os.path.join(C.DATA, cfg["file"])):
            v = C.Video(vid)
            orig = dict(frames=v.n, duration_s=float(v.times[-1] + 1 / 30), width=v.w, height=v.h, fps=30.0,
                        size_mb=os.path.getsize(os.path.realpath(v.path)) / 1e6)
        else:
            saved = os.path.join(OUT, "summary.json")
            if not os.path.exists(saved):
                sys.exit(f"{cfg['file']} is missing and there is no saved {saved} to take its length from (see data/README.md)")
            old = load(saved)["videos"][vid]
            orig = {k: old[k] for k in ("frames", "duration_s", "width", "height", "fps", "size_mb")}
        info[vid] = dict(file=os.path.basename(cfg["file"]), title=cfg["title"], **orig,
                         renders={k: dict(file=f"{vid}_{k}.mp4", size_mb=os.path.getsize(os.path.join(C.OUT, "flow", f"{vid}_{k}.mp4")) / 1e6)
                                  for k in ("dense", "tracks") if os.path.exists(os.path.join(C.OUT, "flow", f"{vid}_{k}.mp4"))})
    return info


def failure_analysis():
    """Where the tracker is off by more than 1 px on the board, and whether OpenCV fails there too."""
    R = rows(os.path.join(T, "board_all_pairs.csv"))
    bad = [r for r in R if f(r, "err_pyramidal") > 1]
    fr = sorted({int(r["frame"]) for r in bad})
    return dict(n=len(bad), n_pairs=len(fr), opencv_also=int(sum(f(r, "err_opencv") > 1 for r in bad)),
                motion_median_px=float(np.median([f(r, "motion_px") for r in bad])) if bad else None,
                motion_median_all_px=float(np.median([f(r, "motion_px") for r in R])),
                share_border=float(np.mean([int(r["corner"]) % 9 in (0, 8) or int(r["corner"]) // 9 in (0, 5) for r in bad])) if bad else None,
                worst_frames=[k for k, _ in __import__("collections").Counter(int(r["frame"]) for r in bad).most_common(6)])


def build_summary():
    import lk_track as L
    cal = load(C.CALIB)
    s = dict(
        videos=video_info(), recordings=C.recordings(),
        calibration={k: v for k, v in cal.items() if k != "picks"},
        segments=segment_table(),
        walk=load(os.path.join(A, "walk.json")), approach=load(os.path.join(A, "approach.json")),
        aperture=load(os.path.join(A, "aperture.json")), rotation=load(os.path.join(A, "rotation.json")),
        foe=load(os.path.join(A, "foe.json")), parallax=load(os.path.join(A, "parallax.json")),
        tracking=load(os.path.join(T, "summary.json")),
        failures=failure_analysis(),
        partB=load(os.path.join(C.OUT, "partB", "sfm.json")),
        references=load(os.path.join(C.DATA, "references.json")),
        params=dict(window=L.WINDOW, levels=L.LEVELS, max_iter=L.MAX_ITER, eps=L.EPS, min_eig=L.MIN_EIG),
    )
    C.save_json(s, os.path.join(OUT, "summary.json"))
    return s


# ------------------------------------------------------------------
# figures
# ------------------------------------------------------------------
def save(fig, name, dpi=130):
    fig.savefig(os.path.join(OUT, name), dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    import matplotlib.pyplot as plt
    plt.close(fig)


def style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def shade_segments(ax, vid):
    cfg = C.recordings()["videos"][vid]
    for k, s in enumerate(cfg["segments"]):
        if k % 2 == 0:
            ax.axvspan(s["start"], s["end"], color="#efeee9", lw=0, zorder=0)


def chart_flow_timeline():
    plt = C._plt()
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.6))
    for ax, vid in zip(axs, ("v1", "v2")):
        st = rows(os.path.join(C.OUT, "flow", f"{vid}_flow_stats.csv"))
        t = np.array([f(r, "t") for r in st])
        shade_segments(ax, vid)
        ax.plot(t, [f(r, "p95_px") for r in st], color=ORANGE, lw=1.4, label="95th percentile (fastest 5% of pixels)")
        ax.plot(t, [f(r, "median_px") for r in st], color=BLUE, lw=2, label="median over the frame")
        cfg = C.recordings()["videos"][vid]
        top = ax.get_ylim()[1]
        import matplotlib.transforms as mt
        tr = mt.blended_transform_factory(ax.transData, ax.transAxes)
        for s in cfg["segments"]:
            ax.text((s["start"] + s["end"]) / 2, 1.01, s["id"].replace("_", " "), ha="center", va="bottom", fontsize=8.5, color=INK2, transform=tr)
        ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, top * 1.4)
        ax.set_ylabel("|flow|, px / frame"); ax.set_title(cfg["title"], loc="left", fontsize=10.5, pad=16)
        ax.set_xlim(0, t.max()); style(ax)
    axs[1].set_xlabel("time (s)")
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1, 0.86), labelcolor=INK2)
    fig.tight_layout()
    save(fig, "chart_flow_timeline.png", 140)


def fig_flow_frames():
    """One frame per segment: the frame and its color-coded dense flow."""
    plt = C._plt()
    from flow_video import FARNEBACK, FULL_COLOR_PX
    picks = [("v1", 4.0, "V1 walking across"), ("v1", 15.5, "V1 walking toward"), ("v1", 40.0, "V1 board moved"),
             ("v2", 8.0, "V2 walking forward"), ("v2", 30.0, "V2 sideways (parallax)"), ("v2", 44.0, "V2 pan (rotation)")]
    fig, ax = plt.subplots(2, 6, figsize=(15, 4.6))
    for k, (vid, t, lab) in enumerate(picks):
        v = C.Video(vid)
        i = v.index(t)
        a, b = v.frame(i), v.frame(i + 1)
        g0 = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (960, 540), interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (960, 540), interpolation=cv2.INTER_AREA)
        fl = cv2.calcOpticalFlowFarneback(g0, g1, None, **FARNEBACK) * 2
        ax[0, k].imshow(C.rgb(cv2.resize(a, (480, 270)))); ax[0, k].set_title(f"{lab}\nt = {t:g} s", fontsize=9)
        ax[1, k].imshow(C.rgb(C.flow_to_color(fl, FULL_COLOR_PX[vid])))
        for r in (0, 1):
            ax[r, k].axis("off")
    fig.tight_layout(rect=(0.0, 0.1, 1, 1))
    leg = fig.add_axes([0.40, 0.0, 0.07, 0.11]); leg.imshow(C.rgb(C.wheel_legend(120))); leg.axis("off")
    fig.text(0.47, 0.035, "hue = direction of motion, saturation = speed, white = still\n"
             "(full color: 10 px/frame in Video 1, 20 px/frame in Video 2)", fontsize=8.5, color=INK2)
    save(fig, "fig_flow_frames.png", 120)


def fig_calibration(cal):
    plt = C._plt()
    d = load(os.path.join(C.OUT, "calibration", "board_corners.json"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    a = axs[0]
    for i in cal["picks"]:
        c = np.array(d["corners"][str(i)])
        a.plot(c[:, 0], c[:, 1], ".", ms=1.5, color=BLUE, alpha=0.5)
    a.set_xlim(0, 1920); a.set_ylim(1080, 0); a.set_aspect("equal")
    a.set_title(f"Board corners in the {cal['frames_used']} calibration frames (1920 × 1080):\nthe board stayed near the center, so distortion is only loosely fixed", fontsize=10)
    a.set_xticks([0, 960, 1920]); a.set_yticks([0, 540, 1080]); style(a, None)
    b = axs[1]
    mc = cal["model_comparison"]
    names = {"k1": "k1", "k1_k2": "k1, k2", "k1_k2_p1_p2": "k1, k2, p1, p2", "k1_centre": "k1, center fixed"}
    y = np.arange(len(mc))
    b.barh(y, [m["heldout_rms_px"] for m in mc], color=[BLUE if m["model"] == cal["model"] else "#9cc0ea" for m in mc], height=0.55)
    for k, m in enumerate(mc):
        b.text(m["heldout_rms_px"] + 0.003, k, f"{m['heldout_rms_px']:.3f} px   fx {m['fx']:.0f}", va="center", fontsize=8.5, color=INK2)
    b.set_yticks(y); b.set_yticklabels([names[m["model"]] for m in mc]); b.invert_yaxis()
    b.set_xlim(0, max(m["heldout_rms_px"] for m in mc) * 1.9)
    b.set_xlabel("reprojection error on held-out frames (px)"); b.set_title("Lens model chosen on held-out frames", fontsize=10)
    style(b, "x")
    fig.tight_layout()
    save(fig, "fig_calibration.png", 140)


def chart_walk(w):
    plt = C._plt()
    rs = rows(os.path.join(A, "walk_frames.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    a = axs[0]
    ins = [r for r in rs if r.get("inside") == "True" and any(w[ph]["t0"] <= f(r, "t") < w[ph]["t1"] for ph in ("out", "back"))]
    t = np.array([f(r, "t") for r in ins]); cx = np.array([f(r, "cx") for r in ins])
    a.plot(t, cx, ".", ms=3, color=BLUE, label="silhouette centroid (background subtraction)")
    for ph in ("out", "back"):
        p = w[ph]
        tt = np.array([p["t0"], p["t1"]])
        m = (t >= p["t0"]) & (t < p["t1"])
        c0 = np.polyfit(t[m], cx[m], 1)
        a.plot(tt, np.polyval(c0, tt), color=INK, lw=1.5)
        dx_, dy_ = (-0.9, 120) if ph == "out" else (1.1, 60)
        a.text(tt.mean() + dx_, np.polyval(c0, tt.mean()) + dy_, f"{abs(p['px_per_s_centroid']):.0f} px/s\n{p['speed_centroid']:.2f} m/s",
               ha="center", fontsize=8.5, color=INK2)
    a.set_xlabel("time (s)"); a.set_ylabel("x (px)"); a.set_title("Position across the frame", fontsize=10); style(a)
    a.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)
    b = axs[1]
    tf = np.array([f(r, "t") for r in rs]); dx = np.array([f(r, "flow_dx_median") if r.get("inside") == "True" else np.nan for r in rs])
    v = dx * w["fps"] * w["Z_stated_m"] / w["fx"]
    b.plot(tf, v, color=BLUE, lw=1, alpha=0.8, label="flow inside the person, per frame")
    for ph in ("out", "back"):
        p = w[ph]; sgn = 1 if p["px_per_s_flow"] > 0 else -1
        b.plot([p["t0"], p["t1"]], [sgn * p["speed_flow"]] * 2, color=ORANGE, lw=2.5)
        b.text((p["t0"] + p["t1"]) / 2, sgn * (p["speed_flow"] + 0.32), f"median {p['speed_flow']:.2f} m/s", ha="center", va="center", fontsize=8.5, color=INK2)
    b.axhline(0, color=AXIS, lw=1)
    b.set_xlabel("time (s)"); b.set_ylabel("horizontal speed (m/s, + = right)")
    b.set_title(f"Speed from the flow (x Z / fx, Z = {w['Z_stated_m']:g} m, fx = {w['fx']:.0f})", fontsize=10); style(b)
    b.set_ylim(-1.2, 1.2)
    fig.tight_layout()
    save(fig, "chart_walk.png", 140)


def chart_approach(ap):
    plt = C._plt()
    rs = rows(os.path.join(A, "approach_frames.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw=dict(width_ratios=[1.7, 1]))
    a = axs[0]
    t = np.array([f(r, "t") for r in rs])
    inv_f = np.array([1 / f(r, "tau_flow_s") if f(r, "tau_flow_s") == f(r, "tau_flow_s") else np.nan for r in rs])
    inv_h = np.array([1 / f(r, "tau_head_s") if f(r, "tau_head_s") == f(r, "tau_head_s") else np.nan for r in rs])
    a.plot(t, inv_f, color=BLUE, lw=1.3, label="flow divergence / 2")
    a.plot(t, inv_h, color=ORANGE, lw=2, label="head top, ds/dt / s (no flow)")
    a.axhline(0, color=AXIS, lw=1)
    hl = ap["head_lost_s"]
    a.axvspan(hl[0], hl[1], color="#efeee9", lw=0)
    a.text((hl[0] + hl[1]) / 2, 0.75, "head out of frame /\ncamera covered", ha="center", fontsize=8.5, color=INK2)
    a.set_ylim(-0.9, 0.9); a.set_xlabel("time (s)"); a.set_ylabel("1 / τ  (1/s)   + approaching")
    a.set_title("Rate of expansion = 1 / time to contact", fontsize=10); style(a)
    a.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK2)
    b = axs[1]
    ok = np.isfinite(inv_f) & np.isfinite(inv_h) & (np.abs(inv_h) > 1 / 8)
    b.scatter(inv_h[ok], inv_f[ok], s=10, color=BLUE, alpha=0.6, linewidths=0)
    lim = 0.8
    b.plot([-lim, lim], [-lim, lim], color=INK2, lw=1, ls="--"); b.text(0.42, 0.55, "equal", color=INK2, fontsize=8.5)
    b.set_xlim(-lim, lim); b.set_ylim(-lim, lim); b.set_aspect("equal")
    b.set_xlabel("1/τ from the head top"); b.set_ylabel("1/τ from the flow")
    b.set_title(f"{ap['n_compared']} frames: same sign {100 * ap['sign_agreement']:.0f}%", fontsize=10); style(b, "both")
    fig.tight_layout()
    save(fig, "chart_approach.png", 140)


def fig_aperture(ap):
    plt = C._plt()
    pts = rows(os.path.join(A, "aperture_points.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw=dict(width_ratios=[1, 1.35]))
    # left: the sample points on a board crop
    v = C.Video("v1")
    d = load(os.path.join(C.OUT, "calibration", "board_corners.json"))
    i = int(pts[len(pts) // 2]["frame"])
    c = np.array(d["corners"][str(i)])
    from analyze_flow import board_samples
    grid = np.mgrid[0:9, 0:6].T.reshape(-1, 2).astype(float)
    Hb, _ = cv2.findHomography(grid, c, 0)
    S = board_samples(9, 6)
    p = cv2.perspectiveTransform(np.array([[s[0], s[1]] for s in S]).reshape(-1, 1, 2), Hb).reshape(-1, 2)
    x0, y0 = c.min(0) - 40; x1, y1 = c.max(0) + 40
    img = v.frame(i)[int(y0):int(y1), int(x0):int(x1)]
    a = axs[0]
    a.imshow(C.rgb(img))
    cols = {"corner": BLUE, "edge": ORANGE, "blank": AQUA}
    for kd, col in cols.items():
        m = np.array([s[2] == kd for s in S])
        a.plot(p[m, 0] - x0, p[m, 1] - y0, "o", ms=5, mfc=col, mec="white", mew=1, label=kd)
    a.axis("off"); a.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3, labelcolor=INK2)
    a.set_title(f"Points tracked on the board ({ap['window']} × {ap['window']} window)", fontsize=10)
    # right: errors per kind
    b = axs[1]
    labels = []
    groups = [("corner", "err_px", "corner (2-D texture)"), ("edge", "err_across", "edge: across"), ("edge", "err_along", "edge: along"),
              ("blank", "err_px", "blank square")]
    rng = np.random.default_rng(0)
    for k, (kd, key, lab) in enumerate(groups):
        e = np.array([f(r, key) for r in pts if r["kind"] == kd])
        e = np.clip(e[np.isfinite(e)], 1e-3, 1e3)
        sub = rng.choice(len(e), min(len(e), 2500), replace=False)
        col = {"corner": BLUE, "edge": ORANGE, "blank": AQUA}[kd]
        b.scatter(e[sub], k + rng.uniform(-0.2, 0.2, len(sub)), s=4, color=col, alpha=0.25, linewidths=0)
        med = np.median(e)
        b.plot([med, med], [k - 0.3, k + 0.3], color=INK, lw=2.2)
        b.text(med * 1.25, k - 0.36, f"median {med:.3f} px" if med < 0.1 else f"median {med:.2f} px", fontsize=8.5, color=INK2)
        labels.append(lab)
    b.set_xscale("log"); b.set_xlim(1e-3, 1e2); b.set_yticks(range(len(groups))); b.set_yticklabels(labels); b.invert_yaxis()
    b.set_xlabel("tracking error vs the board's exact motion (px, log scale)")
    b.set_title(f"{ap['n_pairs']} frame pairs: only corners are determined", fontsize=10); style(b, "x")
    b.spines["left"].set_visible(False); b.tick_params(axis="y", length=0)
    fig.tight_layout()
    save(fig, "fig_aperture.png", 140)


def fig_foe(fo):
    plt = C._plt()
    from analyze_flow import derotate, ego_motion, track_features, undistort
    v = C.Video("v2")
    K, dist = C.intrinsics()
    i = fo["example_frame"]; g = fo["gap_frames"]
    I, J = v.gray(i), v.gray(i + g)
    p0, p1 = track_features(I, J, n=1500)                    # same settings as analyze_flow.analyse_foe
    u0, u1 = undistort(p0, K, dist), undistort(p1, K, dist)
    R, t, m = ego_motion(u0, u1, K)
    c = -R.T @ t
    foe = K @ (c / c[2])
    par = derotate(u0, u1, R, K)
    keep = np.arange(len(u0)) % 3 == 0                        # every third point, so the arrows stay readable
    u0, u1, par = u0[keep], u1[keep], par[keep]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.7))
    img = C.rgb(v.frame(i))
    for a, vec, title in ((axs[0], u1 - u0, f"Measured flow over {g} frames (walking + hand rotation)"),
                          (axs[1], par, "Rotation removed: flow radiates from the FOE")):
        a.imshow(img, alpha=0.75)
        s = 10.0
        a.quiver(u0[:, 0], u0[:, 1], s * vec[:, 0], s * vec[:, 1], angles="xy", scale_units="xy", scale=1, color=BLUE, width=0.0028)
        a.set_title(title + "  (arrows ×10)", fontsize=10); a.axis("off")
    axs[1].plot(foe[0], foe[1], "o", ms=12, mfc="none", mec=ORANGE, mew=2.5)
    axs[1].plot(fo["foe_x_median"], fo["foe_y_median"], "+", ms=14, color="white", mew=2)
    axs[1].annotate(f"FOE of this pair ({foe[0]:.0f}, {foe[1]:.0f})\n+ median of all pairs ({fo['foe_x_median']:.0f}, {fo['foe_y_median']:.0f})",
                    (foe[0], foe[1]), (foe[0] + 150, foe[1] - 260), color="white", fontsize=8.5,
                    bbox=dict(facecolor="black", alpha=0.5, lw=0, pad=2), arrowprops=dict(arrowstyle="-", color="white"))
    for a in axs:
        a.set_xlim(0, 1920); a.set_ylim(1080, 0)
    fig.tight_layout()
    save(fig, "fig_foe.png", 120)


def chart_rotation(ro):
    plt = C._plt()
    rs = rows(os.path.join(A, "rotation_pairs.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    a = axs[0]
    for seg, col in (("turn", BLUE), ("pan", ORANGE)):
        r = [x for x in rs if x["segment"] == seg]
        t = np.array([f(x, "t") for x in r]); yaw = np.array([f(x, "ry_deg") for x in r])
        a.plot(t, np.cumsum(yaw), color=col, lw=2)
        tot = ro[seg]["total_angle_deg"]
        a.text(t[-1] + 0.3, np.cumsum(yaw)[-1], f"{seg}: {tot:.1f}°\n(stated {ro['stated_angles_deg'][seg]:g}°)", va="center", fontsize=8.5, color=INK2)
    a.axhline(0, color=AXIS, lw=1)
    a.set_xlabel("time (s)"); a.set_ylabel("accumulated yaw (degrees)"); a.set_title("Camera rotation from homographies H = K R K⁻¹", fontsize=10)
    a.set_xlim(13, 58); style(a)
    b = axs[1]
    segs = ["pan", "turn", "forward", "sideways"]
    med = [ro[s]["h_resid_median"] for s in segs]
    p90 = [ro[s].get("h_resid_p90", np.nan) for s in segs]
    y = np.arange(len(segs))
    b.barh(y, med, color=[ORANGE, BLUE, "#9cc0ea", "#9cc0ea"], height=0.55)
    for k in y:
        b.text(med[k] + 0.03, k, f"{med[k]:.2f} px" + (f" (90%: {p90[k]:.2f})" if p90[k] == p90[k] else ""), va="center", fontsize=8.5, color=INK2)
    b.set_yticks(y); b.set_yticklabels(["pan (rotation only)", "turn", "walk forward", "walk sideways"]); b.invert_yaxis()
    b.set_xlim(0, max(med) * 2.6); b.set_xlabel("median misfit of one homography (px)")
    b.set_title("Rotation: one mapping fits all depths", fontsize=10); style(b, "x")
    c = axs[2]
    sc = ro["self_calibration"]
    cc = sc["cost_curve"]
    c.plot(cc["f"], cc["cost"], color=BLUE, lw=2)
    c.axvline(sc["f_joint"], color=BLUE, lw=1, ls="--"); c.axvline(sc["f_checkerboard"], color=ORANGE, lw=2)
    c.text(sc["f_joint"] - 30, max(cc["cost"]) * 0.9, f"pan alone\n{sc['f_joint']:.0f}", ha="right", fontsize=8.5, color=INK2)
    c.text(sc["f_checkerboard"] + 30, max(cc["cost"]) * 0.9, f"checkerboard\n{sc['f_checkerboard']:.0f}", fontsize=8.5, color=INK2)
    c.set_xlabel("focal length f (px)"); c.set_ylabel("‖M Mᵀ − I‖, M = K⁻¹HK"); c.set_title("Focal length from the pan alone", fontsize=10)
    c.set_xlim(1100, 2100); style(c)
    fig.tight_layout()
    save(fig, "chart_rotation.png", 140)


def fig_parallax(px):
    plt = C._plt()
    import matplotlib.patches as mp
    from analyze_flow import derotate, ego_motion, undistort
    import lk_track as L
    cfg = load(os.path.join(C.DATA, "parallax_rois.json"))
    v = C.Video(cfg["video"])
    K, dist = C.intrinsics()
    i0 = px["frame"]
    I, J = v.gray(i0), v.gray(i0 + 3)
    p0 = cv2.goodFeaturesToTrack(I.astype(np.uint8), 3000, 0.005, 8).reshape(-1, 2).astype(float)
    r = L.lk_pyramidal(I, J, p0); ok = r["status"] == "ok"
    u0, u1 = undistort(p0[ok], K, dist), undistort(r["p1"][ok], K, dist)
    R, t, m = ego_motion(u0, u1, K)
    par = derotate(u0, u1, R, K)
    s = par @ (t[:2] / np.linalg.norm(t[:2]))
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw=dict(width_ratios=[1.75, 1]))
    a = axs[0]
    a.imshow(C.rgb(v.frame(i0)))
    lo, hi = np.percentile(s, [2, 98])
    sc = a.scatter(p0[ok][:, 0], p0[ok][:, 1], c=np.clip(s, lo, hi), cmap="turbo", s=7, linewidths=0)
    short = {"reference": "A: fence-line tree, 1.83 m", "test": "B: multi-stem tree, 3.81 m", "far": "C: distant woods"}
    for o in cfg["objects"]:
        x1, y1, x2, y2 = o["box"]
        a.add_patch(mp.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="white", lw=1.8, ls="--"))
        lab = short[o["role"]] if o["role"] != "test" else f"B: multi-stem tree, {o['depth_m']} m"
        a.text(x2 - 10 if o["role"] == "reference" else x1 + 10, y2 - 14, lab, color="white", fontsize=8, va="bottom",
               ha="right" if o["role"] == "reference" else "left", bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=2))
    a.axis("off"); a.set_title("Parallax with the rotation removed, t = 34 s (red = nearest)", fontsize=10)
    cb = fig.colorbar(sc, ax=a, fraction=0.025, pad=0.02); cb.set_label("parallax, 3 frames (px)", color=INK2, labelpad=2)
    b = axs[1]
    preds = px["predictions"]
    labs = [f"far woods at {p['far_depth_assumed_m']:g} m" if p["far_depth_assumed_m"] < 1e6 else "far woods at infinity" for p in preds]
    y = np.arange(len(preds))
    b.barh(y, [p["predicted_depth_m"] for p in preds], color=BLUE, height=0.5)
    meas = preds[0]["measured_depth_m"]
    b.axvline(meas, color=ORANGE, lw=2.5); b.text(meas + 0.07, (len(preds) - 1) / 2, f"measured\n{meas} m", color=INK2, fontsize=8.5, va="center")
    for k, p in enumerate(preds):
        b.text(p["predicted_depth_m"] / 2, k, f"{p['predicted_depth_m']:.2f} m", color="white", va="center", ha="center", fontsize=9)
    b.set_yticks(y); b.set_yticklabels(labs); b.invert_yaxis(); b.set_xlim(0, 5)
    b.set_xlabel("predicted depth of the multi-stem tree (m)")
    b.set_title("Depth of B predicted from the flow (scale: A)", fontsize=10); style(b, "x")
    fig.tight_layout()
    save(fig, "fig_parallax.png", 120)


def fig_tracking_pairs():
    plt = C._plt()
    named = load(os.path.join(T, "board_pairs.json"))
    v = C.Video("v1")
    fig, axs = plt.subplots(1, len(named), figsize=(13, 3.9))
    for a, n in zip(axs, named):
        p0, act = np.array(n["p0"]), np.array(n["actual"])
        py, ss = np.array(n["pyramidal"]), np.array(n["single"])
        x0, y0 = act.min(0) - 30; x1, y1 = act.max(0) + 30
        img = v.frame(n["frame"] + 1)[int(y0):int(y1), int(x0):int(x1)]
        a.imshow(C.rgb(img))
        a.plot(p0[:, 0] - x0, p0[:, 1] - y0, "o", ms=4, mfc="none", mec="#ffffff", mew=1, label="corner in frame t")
        a.plot(ss[:, 0] - x0, ss[:, 1] - y0, "x", ms=5, color=ORANGE, mew=1.5, label="single linear step")
        a.plot(act[:, 0] - x0, act[:, 1] - y0, "s", ms=6, mfc="none", mec=AQUA, mew=1.8, label="actual corner in t+1")
        a.plot(py[:, 0] - x0, py[:, 1] - y0, "+", ms=7, color=BLUE, mew=1.8, label="tracked (pyramidal LK)")
        a.axis("off")
        a.set_title(f"{n['percentile']}th percentile motion: {n['motion_px']:.2f} px\nerror: tracked {n['err']['pyramidal']:.3f} px, "
                    f"single step {n['err']['single']:.2f} px", fontsize=9)
    axs[0].legend(frameon=True, fontsize=7.5, loc="lower left", framealpha=0.85)
    fig.tight_layout()
    save(fig, "fig_tracking_pairs.png", 130)


def chart_tracking_errors(tr):
    plt = C._plt()
    rs = rows(os.path.join(T, "board_all_pairs.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.7))
    a = axs[0]
    cols = {"single": ORANGE, "iterative": AQUA, "pyramidal": BLUE, "opencv": INK2}
    names = {"single": "single linear step", "iterative": "iterated, no pyramid",
             "pyramidal": "iterated + pyramid", "opencv": "OpenCV calcOpticalFlowPyrLK"}
    for k in ("single", "iterative", "pyramidal", "opencv"):
        e = np.sort(np.array([f(r, f"err_{k}") for r in rs]))
        e = e[np.isfinite(e)]
        a.plot(np.clip(e, 1e-3, 1e3), np.arange(1, len(e) + 1) / len(e), color=cols[k], lw=2.4 if k == "pyramidal" else 1.5,
               ls="--" if k == "opencv" else "-", label=names[k])
    a.axvline(tr["board"]["reference_noise_px"], color=MUTED, lw=1, ls=":")
    a.text(tr["board"]["reference_noise_px"] * 1.15, 0.62, "← reference noise\n   (upper bound)", fontsize=8, color=INK2)
    a.set_xscale("log"); a.set_xlim(1e-3, 1e2); a.set_ylim(0, 1)
    a.set_xlabel("error vs the actual corner (px, log scale)"); a.set_ylabel("share of corners")
    a.set_title(f"{tr['board']['n_corners']:,} corners in {tr['board']['n_pairs']:,} consecutive pairs", fontsize=10)
    a.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK2); style(a, "both")
    b = axs[1]
    bins = tr["board"]["by_motion"]
    xl = [f"{bn['lo']:g}–{bn['hi']:g}" if bn["hi"] < 100 else f"> {bn['lo']:g}" for bn in bins]
    x = np.arange(len(bins))
    for k in ("single", "iterative", "pyramidal"):
        b.plot(x, [bn[k] for bn in bins], "-o", color=cols[k], lw=2, ms=5, mec=SURFACE, label=names[k])
    b.set_yscale("log"); b.set_xticks(x); b.set_xticklabels(xl)
    b.set_xlabel("actual motion of the corner (px / frame)"); b.set_ylabel("median error (px)")
    b.set_title("The linear step only holds for small motion", fontsize=10); style(b)
    b.set_ylim(0.03, 30)
    for k, bn in enumerate(bins):
        b.text(k, 18, f"n = {bn['n']:,}", ha="center", fontsize=7.5, color=MUTED)
    b.text(len(bins) - 0.9, 0.3, "iterated with and without the pyramid:\nthe two curves coincide here", ha="right", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "chart_tracking_errors.png", 140)


def fig_v2_pairs():
    plt = C._plt()
    d = load(os.path.join(T, "v2_pairs.json"))
    v = C.Video("v2")
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.7))
    for a, (name, e) in zip(axs, d.items()):
        img = C.rgb(v.frame(e["frame"] + 1))
        a.imshow(img)
        P = e["points"]
        p0 = np.array([p["p0"] for p in P]); ncc = np.array([p["ncc"] for p in P]); py = np.array([p["pyramidal"] for p in P])
        good = np.array([p["score"] > 0.9 and np.isfinite(p["ncc"]).all() for p in P])
        err = np.linalg.norm(py - ncc, axis=1)
        sc = a.scatter(ncc[good, 0], ncc[good, 1], c=np.clip(err[good], 0, 0.5), cmap="viridis", s=14, vmin=0, vmax=0.5, linewidths=0)
        a.axis("off")
        a.set_title(f"{'Pan' if name == 'pan' else 'Sideways walk'}: frames {e['frame']}→{e['frame'] + 1}, motion {e['motion_median_px']:.1f} px\n"
                    f"LK vs template match: median {e['err_pyramidal']['median']:.3f} px, 90% {e['err_pyramidal']['p90']:.3f} px", fontsize=9.5)
    cb = fig.colorbar(sc, ax=axs, fraction=0.02, pad=0.01); cb.set_label("|LK − template match| (px)", color=INK2)
    save(fig, "fig_v2_pairs.png", 120)


def all_figures(s):
    os.makedirs(OUT, exist_ok=True)
    cal = load(C.CALIB)
    videos = have_videos()
    for fn, args in ((chart_flow_timeline, ()), (fig_flow_frames, ()), (fig_calibration, (cal,)), (chart_walk, (s["walk"],)),
                     (chart_approach, (s["approach"],)), (fig_aperture, (s["aperture"],)), (fig_foe, (s["foe"],)),
                     (chart_rotation, (load(os.path.join(A, "rotation.json")),)), (fig_parallax, (s["parallax"],)),
                     (fig_tracking_pairs, ()), (chart_tracking_errors, (s["tracking"],)), (fig_v2_pairs, ())):
        if not videos and fn.__name__ in FRAME_FIGURES:
            print(f"  figure: {fn.__name__} kept as saved (it shows video frames; no videos in data/videos/)", flush=True)
            continue
        fn(*args)
        print("  figure:", fn.__name__, flush=True)
    sys.path.insert(0, os.path.join(C.HERE, "partB"))
    import figures as partB_figures
    partB_figures.all_figures()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--rerun", action="store_true", help="run every step again")
    ap.add_argument("--figures-only", action="store_true", help="summary and figures from saved outputs")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not a.figures_only:
        videos = have_videos()
        for script, out in STEPS:
            if a.rerun or not os.path.exists(out):
                if script in VIDEO_STEPS and not videos:
                    print(f"skipping {script}: it needs the videos in data/videos/ (see data/README.md)", flush=True)
                    continue
                print(f"running {script}", flush=True)
                subprocess.run([sys.executable, os.path.join(C.HERE, script)], check=True, cwd=C.HERE)
    s = build_summary()
    all_figures(s)
    b, cal = s["tracking"]["board"], s["calibration"]
    print(f"\ncalibration fx {cal['fx']:.1f} px ({cal['rms_px']:.3f} px RMS); walking {s['walk']['out']['speed_flow']:.2f} m/s; "
          f"turn {s['rotation']['turn']['total_angle_deg']:.1f} deg, pan {s['rotation']['pan']['total_angle_deg']:.1f} deg")
    print(f"tracking: {b['n_corners']} corners, median error {b['solvers']['pyramidal']['median']:.3f} px (single step "
          f"{b['solvers']['single']['median']:.2f} px); results in {OUT}")
    pb = s["partB"]
    print(f"part B: {pb['tracks']['triangulated']} points, {pb['ba']['rms_after_px']:.2f} px; height "
          f"{pb['boundary']['height_mean_cm']:.2f} cm (true 28.5); cameras {pb['camera_error']['rms_cm']:.1f} cm RMS from the tape")


if __name__ == "__main__":
    main()
