"""
README
------
Purpose
    Computes the optical flow between every pair of consecutive frames of a recording and writes two
    H.264 MP4 videos at 1280 x 720 (small enough for a browser; the originals are only read):

    <id>_dense.mp4     Dense flow (Farneback 2003, OpenCV), color-coded with the Middlebury color wheel
                       (Baker et al. 2011): hue = direction of motion, saturation = speed, white = no motion.
                       The color scale is fixed for the whole video (see FULL_COLOR_PX), so colors can be
                       compared over time. Computed at 960 x 540 and scaled back to full-resolution pixels.
    <id>_tracks.mp4    The frame itself with sparse Lucas-Kanade vectors from lk_track.py on a 64 px grid
                       (tracked at half resolution with a 15 x 15 window; arrows drawn up to 3x the motion, 
                       shorter when the motion is large so they do not
                       overlap; the factor is printed on every frame; colored with the same wheel). Points whose
                       window has no texture in two directions (the aperture problem, lam_min below the
                       threshold) are drawn as gray dots: no reliable flow there.

    It also writes one row per frame pair of flow statistics (used by analyze_flow.py and the charts).

Usage
    python flow_video.py                    # both videos, in parallel (about 4 minutes on an Apple M4 Pro)
    python flow_video.py --video v2         # one video
    python flow_video.py --video v1 --start 0 --stop 300    # a short test clip: writes v1_dense_0_300.mp4,
                                                            # v1_tracks_0_300.mp4, v1_flow_stats_0_300.csv

Inputs   data/videos/IMG_0468.mov (v1), data/videos/IMG_0470.mov (v2), data/recordings.json
Outputs  output/flow/v1_dense.mp4, v1_tracks.mp4, v2_dense.mp4, v2_tracks.mp4
         output/flow/v1_flow_stats.csv, v2_flow_stats.csv   per frame pair: frame, time, segment, median |flow|,
             95th percentile, median (dx, dy), share of moving pixels, share of grid points flagged 'aperture',
             median Lucas-Kanade motion of the grid points marked 'ok'

Requirements: numpy, opencv-python, Pillow, ffmpeg (with libx264) on the PATH
"""
import argparse
import csv
import os
import subprocess
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import lk_track as L
import m6_common as C

OUTDIR = os.path.join(C.OUT, "flow")
W_OUT, H_OUT = 1280, 720
FLOW_SCALE = 0.5                        # dense flow at 960 x 540
FARNEBACK = dict(pyr_scale=0.5, levels=4, winsize=21, iterations=3, poly_n=5, poly_sigma=1.1, flags=0)
FULL_COLOR_PX = {"v1": 10.0, "v2": 20.0}   # speed (full-res px per frame) shown at full saturation
GRID = 64                               # LK grid spacing, full-res px
LK_SCALE, LK_WINDOW = 0.5, 15           # sparse LK at half resolution for the overlay
MAX_GAIN = 3.0                          # arrows drawn up to 3x the motion, shorter when motion is large
MOVING_PX = 1.0                         # a pixel "moves" if |flow| > 1 px per frame
FONT = None


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def segment_label(cfg, t):
    for s in cfg["segments"]:
        if s["start"] <= t < s["end"]:
            return s["label"]
    return "between segments"


def dense_flow(g0, g1):
    """Farneback flow from g0 to g1 (uint8 gray, 960 x 540), in full-resolution pixels per frame."""
    f = cv2.calcOpticalFlowFarneback(g0, g1, None, **FARNEBACK)
    return f / FLOW_SCALE


def caption(img, lines, legend=None, legend_text=None):
    """Dark caption strip at the top and an optional color-wheel legend at the bottom left (BGR in, BGR out)."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil, "RGBA")
    n = lines.count("\n") + 1
    d.rectangle([0, 0, W_OUT, 10 + 24 * n], fill=(11, 11, 11, 170))
    d.multiline_text((14, 6), lines, font=FONT, fill=(255, 255, 255, 255), spacing=5)
    if legend is not None:
        s = legend.shape[0]
        y0 = H_OUT - s - 34
        d.rectangle([8, y0 - 8, 8 + s + 16 + 230, H_OUT - 8], fill=(11, 11, 11, 150))
        pil.paste(Image.fromarray(cv2.cvtColor(legend, cv2.COLOR_BGR2RGB)), (16, y0))
        d.text((16 + s + 10, y0 + 6), legend_text, font=FONT_SMALL, fill=(255, 255, 255, 255))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def encoder(path):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{W_OUT}x{H_OUT}", "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                             "-crf", "28", "-maxrate", "1.8M", "-bufsize", "3.6M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def grid_points(w, h):
    ys, xs = np.mgrid[GRID // 2:h:GRID, GRID // 2:w:GRID]
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(float)


def arrow_gain(d, status):
    """Arrow length factor: 3x the motion, but no arrow (90th percentile) longer than 0.6 grid spacing."""
    m = np.hypot(*d[status == "ok"].T) if (status == "ok").any() else np.array([0.0])
    g = min(MAX_GAIN, 0.6 * GRID / max(np.percentile(m, 90), 1e-6))
    return max(0.5, np.floor(g * 2) / 2)


def draw_tracks(frame, p0, d, status, gain):
    out = cv2.resize(frame, (W_OUT, H_OUT), interpolation=cv2.INTER_AREA)
    s = W_OUT / frame.shape[1]
    for (x, y), (u, v), st in zip(p0, d, status):
        a = (int(round(x * s)), int(round(y * s)))
        if st == "aperture":
            cv2.circle(out, a, 2, (150, 150, 150), -1, cv2.LINE_AA)
            continue
        if st != "ok":
            continue
        b = (int(round((x + gain * u) * s)), int(round((y + gain * v) * s)))
        if np.hypot(u, v) < 0.3:
            cv2.circle(out, a, 2, (255, 255, 255), -1, cv2.LINE_AA)
            continue
        hue = tuple(int(c) for c in C.flow_to_color(np.array([[[u, v]]]), max_mag=1e-6)[0, 0])
        cv2.arrowedLine(out, a, b, (20, 20, 20), 4, cv2.LINE_AA, tipLength=0.3)
        cv2.arrowedLine(out, a, b, hue, 2, cv2.LINE_AA, tipLength=0.3)
    return out


def render(vid, start=0, stop=None):
    global FONT, FONT_SMALL
    FONT, FONT_SMALL = font(18), font(15)
    os.makedirs(OUTDIR, exist_ok=True)
    v = C.Video(vid)
    cfg = v.cfg
    stop = v.n if stop is None else min(stop, v.n)
    tag = "" if (start == 0 and stop == v.n) else f"_{start}_{stop}"
    full = FULL_COLOR_PX[vid]
    legend = C.wheel_legend(96, 1.0)
    dense_enc = encoder(os.path.join(OUTDIR, f"{vid}_dense{tag}.mp4"))
    track_enc = encoder(os.path.join(OUTDIR, f"{vid}_tracks{tag}.mp4"))
    p_full = grid_points(v.w, v.h)
    rows = []
    prev, prev_small, prev_lk = None, None, None
    for i, f in v.frames(start, stop):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, None, fx=FLOW_SCALE, fy=FLOW_SCALE, interpolation=cv2.INTER_AREA)
        lk_img = cv2.resize(g, None, fx=LK_SCALE, fy=LK_SCALE, interpolation=cv2.INTER_AREA).astype(np.float64)
        if prev is None:
            flow = np.zeros(small.shape + (2,), np.float32)
            d = np.zeros_like(p_full); status = np.full(len(p_full), "none", object)
        else:
            flow = dense_flow(prev_small, small)
            r = L.lk_pyramidal(prev_lk, lk_img, p_full * LK_SCALE, window=LK_WINDOW)
            d, status = r["d"] / LK_SCALE, r["status"]
        t = v.times[i]
        mag = np.hypot(flow[..., 0], flow[..., 1])
        if prev is not None:
            rows.append(dict(frame=i - 1, t=round(float(v.times[i - 1]), 4), segment=segment_label(cfg, v.times[i - 1]),
                             median_px=float(np.median(mag)), p95_px=float(np.percentile(mag, 95)),
                             median_dx=float(np.median(flow[..., 0])), median_dy=float(np.median(flow[..., 1])),
                             moving_share=float((mag > MOVING_PX).mean()),
                             aperture_share=float(np.mean(status == "aperture")),
                             lk_median_px=float(np.median(np.hypot(*d[status == "ok"].T))) if (status == "ok").any() else float("nan")))
        label = f"{cfg['title']}   t = {t:5.2f} s   {segment_label(cfg, t)}"
        col = cv2.resize(C.flow_to_color(flow, full), (W_OUT, H_OUT), interpolation=cv2.INTER_NEAREST)
        dense_enc.stdin.write(caption(col, label + "\nDense optical flow (Farneback), color-coded", legend,
                                      f"direction = color\nfull color = {full:g} px/frame\nwhite = no motion").tobytes())
        gain = arrow_gain(d, status) if prev is not None else MAX_GAIN
        tr = draw_tracks(f, p_full, d, status, gain) if prev is not None else cv2.resize(f, (W_OUT, H_OUT), interpolation=cv2.INTER_AREA)
        track_enc.stdin.write(caption(tr, label + f"\nLucas-Kanade (lk_track.py) on a 64 px grid; arrows x{gain:g}; "
                                                    "white dot = no motion; gray dot = aperture (no texture)").tobytes())
        prev, prev_small, prev_lk = g, small, lk_img
        if (i - start) % 300 == 0:
            print(f"[{vid}] frame {i}/{stop}", flush=True)
    for e in (dense_enc, track_enc):
        e.stdin.close(); e.wait()
    with open(os.path.join(OUTDIR, f"{vid}_flow_stats{tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[{vid}] done: {len(rows)} frame pairs -> {OUTDIR}")
    return vid


def _job(args):
    return render(*args)


def main():
    ap = argparse.ArgumentParser(description="Optical flow of the recordings, rendered as H.264 videos.")
    ap.add_argument("--video", choices=["v1", "v2"], help="one video (default: both, in parallel)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    a = ap.parse_args()
    vids = [a.video] if a.video else ["v1", "v2"]
    if len(vids) == 1:
        render(vids[0], a.start, a.stop)
    else:
        with Pool(2) as p:
            p.map(_job, [(v, a.start, a.stop) for v in vids])


if __name__ == "__main__":
    main()
