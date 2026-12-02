"""
README
------
Purpose
    Tracks pixels from frame t to frame t+1 with the Lucas-Kanade method, implemented directly from the
    derivation in the PDF report (no OpenCV tracking call).
    Three versions, each a step further:

    lk_single_step   The two-frame "textbook" set-up: one least-squares solve of the optical
                     flow constraint over a window, I_x u + I_y v + I_t = 0. Exact only for motion well
                     under a pixel, because it rests on a first-order Taylor expansion.
    lk_iterative     Newton-Raphson refinement: warp frame t+1 by the current estimate with
                     bilinear interpolation, solve again for the remaining motion, repeat. How far it reaches
                     depends on the texture: on the checkerboard it stays sub-pixel even above 8 px of motion,
                     but on the Video 2 pan pair (8.9 px) its median error is 4.3 px
                     (output/tracking/summary.json).
    lk_pyramidal     Coarse-to-fine: run the iteration on 2x-downsampled copies first,
                     so a 20 px motion is 2.5 px at level 3. Used for all real tracking.

    bilinear(I, x, y), used for every sub-pixel sample.
    Each result carries the structure tensor's eigenvalues: a small minimum eigenvalue means the window
    has texture in one direction at most (an edge or a blank area) and the motion is not determined
    (the aperture problem). Such points are flagged, not silently returned.

Usage (from the repository root)
    # two committed frames of Video 1 (frames 1531 and 1532); the points are two checkerboard corners
    python lk_track.py --image1 output/demo/v1_board/t.png --image2 output/demo/v1_board/t1.png --points 975.057,692.173 1003.432,690.967
    # straight from a recording (needs the original video in data/videos/ and ffprobe)
    python lk_track.py --video v1 --frame 1100 --points 900,500 1000,520
    --window (default 21) and --levels (default 3) change the window side and the number of pyramid levels.
    Prints, for each point: the tracked position in the next frame, the displacement, the displacement
    from the single linear step, the iterations, the eigenvalues of the structure tensor, and the status.
    In the first example the corners found by the checkerboard detector in frame 1532 are (975.106, 687.263)
    and (1003.358, 686.130) (output/demo/v1_board/meta.json); the tracker lands within about 0.1 px of them.

Inputs   two frames (from a recording in data/recordings.json, or two image files)
Outputs  printed table (and, as a library, numpy arrays)

Requirements: numpy, opencv-python (only for reading images and the 2x pyramid reduction);
              --video also needs ffprobe (part of ffmpeg), through m6_common.py
"""
import argparse

import cv2
import numpy as np

WINDOW = 21          # window side (pixels); 21 x 21 like OpenCV's default
LEVELS = 3           # pyramid levels above the full-resolution image
MAX_ITER = 30
EPS = 0.01           # stop when the update is below 0.01 px
MIN_EIG = 1.0        # minimum eigenvalue of G / window area (gray levels^2 per px^2) below which a point is untrackable


# ------------------------------------------------------------------
# bilinear interpolation
# ------------------------------------------------------------------
def bilinear(I, x, y):
    """I(x, y) at real-valued column x and row y, from the four surrounding pixels:
        I = (1-a)(1-b) I[y0, x0] + a(1-b) I[y0, x0+1] + (1-a) b I[y0+1, x0] + a b I[y0+1, x0+1]
    with x0 = floor(x), y0 = floor(y), a = x - x0, b = y - y0. Points outside the image take the nearest
    edge value (border replicate). x and y may be arrays of any (equal) shape."""
    I = np.asarray(I, np.float64)
    H, W = I.shape
    x = np.clip(np.asarray(x, np.float64), 0, W - 1)
    y = np.clip(np.asarray(y, np.float64), 0, H - 1)
    x0 = np.minimum(np.floor(x).astype(int), W - 2)
    y0 = np.minimum(np.floor(y).astype(int), H - 2)
    a, b = x - x0, y - y0
    return ((1 - a) * (1 - b) * I[y0, x0] + a * (1 - b) * I[y0, x0 + 1]
            + (1 - a) * b * I[y0 + 1, x0] + a * b * I[y0 + 1, x0 + 1])


def gradients(I):
    """Central differences: I_x = [I(x+1) - I(x-1)] / 2, I_y likewise; one-sided at the border."""
    I = np.asarray(I, np.float64)
    return np.gradient(I, axis=1), np.gradient(I, axis=0)


def _offsets(window):
    r = (window - 1) / 2
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    return ox.ravel(), oy.ravel()


def _tensor(Ix_w, Iy_w):
    """Structure tensor G = sum over the window of [[Ix^2, IxIy], [IxIy, Iy^2]], per point."""
    gxx, gxy, gyy = (Ix_w ** 2).sum(-1), (Ix_w * Iy_w).sum(-1), (Iy_w ** 2).sum(-1)
    tr, det = gxx + gyy, gxx * gyy - gxy ** 2
    disc = np.sqrt(np.maximum((gxx - gyy) ** 2 / 4 + gxy ** 2, 0))
    lam_max, lam_min = tr / 2 + disc, tr / 2 - disc
    return gxx, gxy, gyy, det, lam_min, lam_max


def _solve(gxx, gxy, gyy, det, bx, by):
    """Solve G [u, v] = [bx, by] for 2x2 G by Cramer's rule; NaN where G is singular."""
    ok = det > 1e-9 * np.maximum(gxx + gyy, 1e-12) ** 2
    d = np.where(ok, det, np.nan)
    return (gyy * bx - gxy * by) / d, (gxx * by - gxy * bx) / d


# ------------------------------------------------------------------ 
# the two-frame set-up, one linear solve
# ------------------------------------------------------------------
def lk_single_step(I, J, pts, window=WINDOW):
    """Classic Lucas-Kanade between frames I (t) and J (t+1) at points pts (N x 2, x = column, y = row).
    Builds A = [I_x  I_y] and b = -I_t over the window and solves A^T A d = A^T b once.
    Returns dict with 'd' (N x 2 displacement), 'lam_min', 'lam_max' (eigenvalues of G / window area)."""
    pts = np.atleast_2d(np.asarray(pts, np.float64))
    I, J = np.asarray(I, np.float64), np.asarray(J, np.float64)
    Ix, Iy = gradients(I)
    ox, oy = _offsets(window)
    X, Y = pts[:, :1] + ox, pts[:, 1:] + oy
    ix, iy = bilinear(Ix, X, Y), bilinear(Iy, X, Y)
    it = bilinear(J, X, Y) - bilinear(I, X, Y)                # temporal derivative I_t = J - I
    gxx, gxy, gyy, det, lmin, lmax = _tensor(ix, iy)
    u, v = _solve(gxx, gxy, gyy, det, -(ix * it).sum(-1), -(iy * it).sum(-1))
    n = window * window
    return dict(d=np.column_stack([u, v]), lam_min=lmin / n, lam_max=lmax / n)


# ------------------------------------------------------------------
# iterative refinement at one level
# ------------------------------------------------------------------
def _iterate(I, J, Ix, Iy, pts, guess, window, max_iter, eps):
    """Newton-Raphson Lucas-Kanade at one image scale.
    The gradient of frame t at the window (so G) is computed once; each iteration samples frame t+1 at
    x + guess + v with bilinear interpolation, forms the mismatch dI = I(x) - J(x + guess + v), and solves
    G eta = sum dI [I_x, I_y] for the remaining motion eta."""
    ox, oy = _offsets(window)
    X, Y = pts[:, :1] + ox, pts[:, 1:] + oy
    Iw = bilinear(I, X, Y)
    ix, iy = bilinear(Ix, X, Y), bilinear(Iy, X, Y)
    gxx, gxy, gyy, det, lmin, lmax = _tensor(ix, iy)
    v = np.zeros_like(pts)
    iters = np.zeros(len(pts), int)
    active = np.ones(len(pts), bool)
    for k in range(max_iter):
        if not active.any():
            break
        a = np.nonzero(active)[0]
        Jw = bilinear(J, X[a] + guess[a, :1] + v[a, :1], Y[a] + guess[a, 1:] + v[a, 1:])
        dI = Iw[a] - Jw
        eu, ev = _solve(gxx[a], gxy[a], gyy[a], det[a], (dI * ix[a]).sum(-1), (dI * iy[a]).sum(-1))
        bad = ~np.isfinite(eu) | ~np.isfinite(ev)
        eu, ev = np.where(bad, 0, eu), np.where(bad, 0, ev)
        v[a, 0] += eu
        v[a, 1] += ev
        iters[a] += 1
        active[a[(np.hypot(eu, ev) < eps) | bad]] = False
    Jw = bilinear(J, X + guess[:, :1] + v[:, :1], Y + guess[:, 1:] + v[:, 1:])
    resid = np.sqrt(((Iw - Jw) ** 2).mean(-1))
    n = window * window
    return v, iters, lmin / n, lmax / n, resid


def lk_iterative(I, J, pts, window=WINDOW, max_iter=MAX_ITER, eps=EPS):
    """Iterative Lucas-Kanade at full resolution only (no pyramid)."""
    pts = np.atleast_2d(np.asarray(pts, np.float64))
    I, J = np.asarray(I, np.float64), np.asarray(J, np.float64)
    Ix, Iy = gradients(I)
    v, iters, lmin, lmax, resid = _iterate(I, J, Ix, Iy, pts, np.zeros_like(pts), window, max_iter, eps)
    return dict(d=v, iterations=iters, lam_min=lmin, lam_max=lmax, residual=resid)


# ------------------------------------------------------------------
# pyramid
# ------------------------------------------------------------------
def pyramid(I, levels):
    """[I_0, I_1, ..., I_L]: each level low-pass filtered with the 5-tap binomial [1 4 6 4 1]/16 and
    subsampled by 2 (cv2.pyrDown), as in Bouguet (2000)."""
    out = [np.asarray(I, np.float32)]
    for _ in range(levels):
        out.append(cv2.pyrDown(out[-1]))
    return [o.astype(np.float64) for o in out]


def lk_pyramidal(I, J, pts, window=WINDOW, levels=LEVELS, max_iter=MAX_ITER, eps=EPS, min_eig=MIN_EIG,
                 pyr_I=None, pyr_J=None):
    """Pyramidal iterative Lucas-Kanade). Returns dict:
        p1          tracked positions in J (N x 2)
        d           displacement p1 - p0
        status      'ok' | 'aperture' (lam_min below min_eig: blank or edge-only window) | 'lost' (left the image)
        iterations  iterations at full resolution; lam_min, lam_max, residual at full resolution"""
    pts = np.atleast_2d(np.asarray(pts, np.float64))
    if pyr_I is None:          # coarsest level must stay at least two windows tall (1080p: level 3 is 135 px)
        h = min(np.asarray(I).shape)
        levels = int(min(levels, max(0, np.floor(np.log2(h / (2 * window))))))
    PI = pyr_I or pyramid(I, levels)
    PJ = pyr_J or pyramid(J, levels)
    g = np.zeros_like(pts)
    for L in range(len(PI) - 1, -1, -1):
        IL, JL = PI[L], PJ[L]
        Ix, Iy = gradients(IL)
        pL = pts / 2 ** L
        v, iters, lmin, lmax, resid = _iterate(IL, JL, Ix, Iy, pL, g, window, max_iter, eps)
        g = g + v
        if L > 0:
            g = 2 * g
    p1 = pts + g
    H, W = np.asarray(PI[0]).shape
    status = np.full(len(pts), "ok", dtype=object)
    status[lmin < min_eig] = "aperture"
    out = (p1[:, 0] < 0) | (p1[:, 0] > W - 1) | (p1[:, 1] < 0) | (p1[:, 1] > H - 1) | ~np.isfinite(p1).all(1)
    status[out] = "lost"
    return dict(p1=p1, d=g, status=status, iterations=iters, lam_min=lmin, lam_max=lmax, residual=resid)


def track(I, J, pts, **kw):
    """Convenience: pyramidal LK, returning (p1, status)."""
    r = lk_pyramidal(I, J, pts, **kw)
    return r["p1"], r["status"]


# ------------------------------------------------------------------ 
# command line
# ------------------------------------------------------------------
def _parse_points(items):
    return np.array([[float(v) for v in s.split(",")] for s in items], float)


def main():
    ap = argparse.ArgumentParser(description="Track pixels from frame t to t+1 with the Lucas-Kanade method.")
    ap.add_argument("--video", help="recording id from data/recordings.json (v1 or v2)")
    ap.add_argument("--frame", type=int, help="frame t (the next frame is t+1)")
    ap.add_argument("--image1"); ap.add_argument("--image2")
    ap.add_argument("--points", nargs="+", required=True, help="x,y pixel positions in frame t")
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--levels", type=int, default=LEVELS)
    a = ap.parse_args()
    if a.video:
        import m6_common as C
        v = C.Video(a.video)
        I, J = v.gray(a.frame), v.gray(a.frame + 1)
    else:
        I = cv2.imread(a.image1, cv2.IMREAD_GRAYSCALE).astype(np.float64)
        J = cv2.imread(a.image2, cv2.IMREAD_GRAYSCALE).astype(np.float64)
    p0 = _parse_points(a.points)
    r = lk_pyramidal(I, J, p0, window=a.window, levels=a.levels)
    s = lk_single_step(I, J, p0, window=a.window)
    print(f"{'point (t)':>18} {'tracked (t+1)':>18} {'displacement':>16} {'single step':>16} {'iter':>4} "
          f"{'lam_min':>8} {'lam_max':>8}  status")
    for k in range(len(p0)):
        print(f"{p0[k, 0]:8.2f},{p0[k, 1]:8.2f}  {r['p1'][k, 0]:8.2f},{r['p1'][k, 1]:8.2f}  "
              f"{r['d'][k, 0]:+7.2f},{r['d'][k, 1]:+7.2f}  {s['d'][k, 0]:+7.2f},{s['d'][k, 1]:+7.2f}  "
              f"{r['iterations'][k]:4d} {r['lam_min'][k]:8.1f} {r['lam_max'][k]:8.1f}  {r['status'][k]}")


if __name__ == "__main__":
    main()
