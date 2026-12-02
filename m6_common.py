"""
README
------
Purpose
    Small helpers used by every Module 6 script: paths, the recordings file (data/recordings.json),
    reading frames from the two videos by index, frame timestamps, the camera intrinsics found by
    calibrate_video.py, the optical-flow color code, and chart styling.

Usage
    import m6_common as C
    v = C.Video("v1")                    # data/videos/IMG_0468.mov
    g = v.gray(1100)                     # frame 1100 as float32 gray levels 0-255
    K, dist = C.intrinsics()             # 3x3 camera matrix and distortion (video mode)
    rgb = C.flow_to_color(flow)          # H x W x 3 uint8 (BGR) color-coded flow

Inputs   data/recordings.json, data/videos/*.mov, output/calibration/video_calibration.json
Outputs  output/cache/<video>_times.json (frame timestamps, written once)

Requirements: numpy, opencv-python, matplotlib; ffprobe (part of ffmpeg) on the PATH for the frame times
"""
import json
import os
import subprocess

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "output")
CACHE = os.path.join(OUT, "cache")
CALIB = os.path.join(OUT, "calibration", "video_calibration.json")

# chart styling: same validated categorical slots and neutral chrome as Modules 2, 3 and 4
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BGR = {"blue": (214, 120, 42), "orange": (52, 104, 235), "aqua": (122, 175, 27), "amber": (0, 169, 242)}


def recordings():
    return json.load(open(os.path.join(DATA, "recordings.json")))


def person_height_m():
    p = recordings()["person"]
    return (p["height_barefoot_in"] + p["sole_thickness_in"]) * 0.0254


class Video:
    """Random access to one recording. Frame i is the i-th displayed frame (OpenCV and ffmpeg agree)."""

    def __init__(self, vid):
        self.id = vid
        self.cfg = recordings()["videos"][vid]
        self.path = os.path.join(DATA, self.cfg["file"])
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open {self.path}: put the original video there (see data/README.md)")
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._next = 0
        self._times = None
        # CAP_PROP_FRAME_COUNT counts packets (2094 for Video 1); only displayed frames decode (2087)
        self.n = len(self.times)

    def frame(self, i):
        """BGR uint8 frame i (sequential reads avoid seeking)."""
        if i != self._next:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = self.cap.read()
        if not ok:
            raise IndexError(f"{self.id}: frame {i} of {self.n}")
        self._next = i + 1
        return f

    def gray(self, i):
        return cv2.cvtColor(self.frame(i), cv2.COLOR_BGR2GRAY).astype(np.float32)

    def frames(self, start=0, stop=None, step=1):
        stop = self.n if stop is None else min(stop, self.n)
        for i in range(start, stop):
            f = self.frame(i)
            if (i - start) % step == 0:
                yield i, f

    @property
    def times(self):
        """Presentation time (s) of every displayed frame, from ffprobe; cached."""
        if self._times is None:
            os.makedirs(CACHE, exist_ok=True)
            p = os.path.join(CACHE, f"{self.id}_times.json")
            if not os.path.exists(p):
                out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                      "frame=best_effort_timestamp_time", "-of", "csv=p=0", self.path],
                                     capture_output=True, text=True, check=True).stdout
                t = [float(x.strip().strip(",")) for x in out.split() if x.strip().strip(",")]
                json.dump(t, open(p, "w"))
            self._times = np.array(json.load(open(p)))
        return self._times

    def index(self, t):
        """Frame index nearest to time t (s)."""
        return int(np.argmin(np.abs(self.times - t)))

    def segment(self, seg_id):
        s = next(s for s in self.cfg["segments"] if s["id"] == seg_id)
        return s


def intrinsics(path=CALIB):
    """(K 3x3, dist coefficients) for 1920 x 1080 video mode, from calibrate_video.py."""
    c = json.load(open(path))
    return np.array(c["K"], float), np.array(c["dist"], float)


def _clean(o):
    """NaN / inf -> None, numpy -> Python, recursively (strict JSON, readable by JavaScript)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    obj = _clean(obj)

    def conv(o):
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        raise TypeError(type(o))
    json.dump(obj, open(path, "w"), indent=1, default=conv, allow_nan=False)


# ------------------------------------------------------------------ 
# flow color code
# ------------------------------------------------------------------ 
def _colorwheel():
    """The color wheel of the Middlebury optical-flow benchmark: hue = direction,
    saturation = speed. Segments red-yellow-green-cyan-blue-magenta with 15, 6, 4, 11, 13, 6 steps."""
    RY, YG, GC, CB, BM, MR = 15, 6, 4, 11, 13, 6
    wheel = np.zeros((RY + YG + GC + CB + BM + MR, 3))
    c = 0
    for n, a, b in ((RY, (255, 0, 0), (255, 255, 0)), (YG, (255, 255, 0), (0, 255, 0)), (GC, (0, 255, 0), (0, 255, 255)),
                    (CB, (0, 255, 255), (0, 0, 255)), (BM, (0, 0, 255), (255, 0, 255)), (MR, (255, 0, 255), (255, 0, 0))):
        t = np.arange(n)[:, None] / n
        wheel[c:c + n] = (1 - t) * np.array(a) + t * np.array(b)
        c += n
    return wheel


WHEEL = _colorwheel()


def flow_to_color(flow, max_mag=None):
    """Color-coded flow (BGR uint8). Direction -> hue, magnitude / max_mag -> saturation.
    Image coordinates: x right, y DOWN. Rightward motion is red, downward yellow, leftward cyan,
    upward blue-violet; white means no motion."""
    u, v = flow[..., 0], flow[..., 1]
    mag = np.hypot(u, v)
    if max_mag is None:
        max_mag = max(np.percentile(mag, 99), 1e-6)
    r = np.clip(mag / max_mag, 0, 1)
    a = np.arctan2(-v, -u) / np.pi                          # -1..1
    fk = (a + 1) / 2 * (len(WHEEL) - 1)
    k0 = np.floor(fk).astype(int)
    k1 = (k0 + 1) % len(WHEEL)
    f = (fk - k0)[..., None]
    col = (1 - f) * WHEEL[k0] + f * WHEEL[k1]               # RGB
    col = 255 - r[..., None] * (255 - col)                  # white at zero motion
    col[mag / max_mag > 1] *= 0.75
    return col[..., ::-1].astype(np.uint8)


def wheel_legend(size=120, max_mag=1.0):
    """Square image of the color code (BGR), for the corner of the flow videos and figures."""
    y, x = np.mgrid[:size, :size].astype(float)
    c = (size - 1) / 2
    flow = np.dstack([(x - c) / c * max_mag, (y - c) / c * max_mag])
    img = flow_to_color(flow, max_mag)
    img[np.hypot(x - c, y - c) > c] = 255
    return img


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK, "axes.titlesize": 11, "axes.facecolor": SURFACE,
                         "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
