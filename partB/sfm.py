"""
README
------
Purpose
    Reconstructs the front panel of a cereal box (a flat object) and the four cameras that photographed it, from
    the photos alone plus one known length, and checks the result against the tape-measured camera positions,
    the box's measured height and an independent single-view method.

    1  Undistort the photos and reused the Module 2 photo-mode calibration (data/partB/photo_calibration.json).
    2  SIFT features on the box (the hand-marked panel outline, grown by 6 %, is the search mask), mutual
       nearest-neighbor matches with Lowe's ratio test, for all 6 pairs of photos.
    3  One homography per pair: RANSAC (OpenCV), then this file's own normalized DLT on the inliers.
    4  Pose from a homography: H = K (R + t n^T / d) K^-1 is decomposed with this file's own
       implementation (Ma, Soatto, Kosecka & Sastry 2004, section 5.3); it gives up to two physically possible
       answers per pair. The true one is the answer that agrees, across all three pairs with the reference
       photo, on the plane's normal (the plane is the same in every pair). Distances are in units of d, the
       reference camera's distance to the plane.
    5  Tracks: matches chained across photos; each track triangulated from all its photos (linear DLT).
    6  Bundle adjustment: all camera poses and 3-D points refined together to minimize the reprojection
       error (scipy least_squares, sparse Jacobian, robust soft-L1 loss). The points are NOT forced onto a plane,
       so how flat they come out is a test (the plane-fit residual).
    7  Boundary: the four edges of the panel are found in every photo by fitting straight lines to the color
       edge near the hand-marked outline; the corners are the line intersections. Each corner is then
       triangulated from all four photos with the bundle-adjusted cameras.
    8  Scale and frame: the panel's known width (19.5 cm) fixes the scale; the origin is the bottom-left
       corner, x along the bottom edge, z the plane normal towards the cameras. The height (28.5 cm) is the check.
    9  Checks: camera positions vs the tape; each camera again from its own photo alone (perspective-n-point on
       the four corners with the known 19.5 x 28.5 cm size); the essential matrix on the same matches; the whole
       reconstruction repeated with each photo left out.

Usage (from the repository root; about 15 s)
    python partB/sfm.py                # writes output/partB/*
    python partB/sfm.py --quiet

Inputs   data/partB/views.json (photos, measured positions, hand-marked corners, box size)
         data/partB/photo_calibration.json (intrinsics), data/partB/images/*.jpg
Outputs  output/partB/sfm.json      every number (read by figures.py, validate.py and the report)
         output/partB/cameras.json  the submission file: intrinsics and, per photo, R, t, position and angles
         output/partB/scene.json    points, boundary and cameras (for the 3-D viewer of the course web app)
         output/partB/points.ply    the reconstructed points with their colors (opens in MeshLab, Blender, ...)
         output/partB/edges.json, arrays.npz   edge samples, points, observations and matches, for figures.py
         output/partB/undistorted/<id>.jpg, rectified/<id>.jpg (the panel front-on through each camera),
         output/partB/web/<id>.jpg (small crops around the box, for the web app)

Requirements: numpy, opencv-python (with SIFT, 4.4+), scipy
"""
import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
M6 = os.path.dirname(HERE)
sys.path.insert(0, M6)
import m6_common as C  # noqa: E402

DATA = os.path.join(M6, "data", "partB")
OUT = os.path.join(M6, "output", "partB")
CORNERS = ["BL", "BR", "TR", "TL"]          # order round the panel: bottom-left, bottom-right, top-right, top-left

# parameters (all reported in sfm.json)
MAX_FEATURES = 8000      # SIFT keypoints per photo
RATIO = 0.75             # Lowe's ratio test
MASK_GROW = 0.06         # the box outline grown by 6 % about its center = where features are looked for
RANSAC_PX = 2.0          # homography inlier threshold, px
TRI_MAX_PX = 10.0        # a track is kept if, with the starting poses, it reprojects within this in every photo
BA_LOSS_PX = 1.0         # soft-L1 scale of the bundle adjustment
INLIER_PX = 3.0          # residual below which a bundle-adjusted observation counts as an inlier
EDGE_SEARCH = 10.0       # px either side of the marked edge searched for the real edge
EDGE_SIGMA = 1.5         # Gaussian smoothing before the color gradient
CORNER_MAX_SHIFT = 15.0  # a refined corner further than this from the marked one is rejected (keeps the mark)


# ----------------------------------------------------------------------------------------------- 
# inputs
# -----------------------------------------------------------------------------------------------
def load_inputs():
    cfg = json.load(open(os.path.join(DATA, "views.json")))
    cal = json.load(open(os.path.join(DATA, "photo_calibration.json")))
    K = np.array(cal["K"], float)
    d = cal["dist_coeffs"]
    dist = np.array([d["k1"], d["k2"], d["p1"], d["p2"], d["k3"]], float)
    return cfg, cal, K, dist


def undistort_points(px, K, dist):
    """Pixel positions in the original photo -> the same pixels in the undistorted photo (camera matrix K)."""
    px = np.asarray(px, float).reshape(-1, 1, 2)
    return cv2.undistortPoints(px, K, dist, P=K).reshape(-1, 2)


def load_views(cfg, K, dist, save_dir=None):
    views = []
    for v in cfg["views"]:
        img = cv2.imread(os.path.join(DATA, v["file"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(v["file"])
        und = cv2.undistort(img, K, dist, None, K)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, v["id"] + ".jpg"), und, [cv2.IMWRITE_JPEG_QUALITY, 90])
        marked = np.array([v["corners_px"][c] for c in CORNERS], float)
        views.append({"id": v["id"], "file": v["file"], "original_name": v["original_name"], "img": und,
                      "gray": cv2.cvtColor(und, cv2.COLOR_BGR2GRAY), "measured": v["measured_cm"],
                      "marked_px": marked, "marked_und": undistort_points(marked, K, dist)})
    return views


# ----------------------------------------------------------------------------------------------- 
# features
# -----------------------------------------------------------------------------------------------
def object_mask(shape, quad, grow=MASK_GROW):
    c = quad.mean(axis=0)
    poly = (c + (quad - c) * (1 + grow)).round().astype(np.int32)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, poly, 255)
    return m


def detect(gray, mask):
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES)
    kps, desc = sift.detectAndCompute(gray, mask)
    return np.array([k.pt for k in kps], float), desc


def match(d1, d2, ratio=RATIO):
    """Mutual nearest neighbors that also pass the ratio test. Returns (M, 2) index pairs."""
    bf = cv2.BFMatcher(cv2.NORM_L2)
    fwd = bf.knnMatch(d1, d2, k=2)
    bwd = bf.knnMatch(d2, d1, k=1)
    back = {m[0].queryIdx: m[0].trainIdx for m in bwd if m}
    out = [(a.queryIdx, a.trainIdx) for a, b in (p for p in fwd if len(p) == 2)
           if a.distance < ratio * b.distance and back.get(a.trainIdx) == a.queryIdx]
    return np.array(out, int).reshape(-1, 2)


# ----------------------------------------------------------------------------------------------- 
# homography
# -----------------------------------------------------------------------------------------------
def hartley_normalise(x):
    """Similarity T with T x: centroid at 0, mean distance sqrt(2) (Hartley 1997)."""
    c = x.mean(axis=0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(x - c, axis=1))
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def dlt_homography(x1, x2):
    """Normalized direct linear transform: H with x2 ~ H x1 from >= 4 point pairs."""
    T1, T2 = hartley_normalise(x1), hartley_normalise(x2)
    a = (T1 @ np.c_[x1, np.ones(len(x1))].T).T
    b = (T2 @ np.c_[x2, np.ones(len(x2))].T).T
    A = np.zeros((2 * len(a), 9))
    for i, (p, q) in enumerate(zip(a, b)):
        A[2 * i] = [*(-p), 0, 0, 0, *(q[0] * p)]
        A[2 * i + 1] = [0, 0, 0, *(-p), *(q[1] * p)]
    Hn = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ Hn @ T1
    return H / H[2, 2]


def apply_h(H, x):
    y = (H @ np.c_[x, np.ones(len(x))].T).T
    return y[:, :2] / y[:, 2:3]


def fit_homography(x1, x2, thr=RANSAC_PX):
    """RANSAC (OpenCV) for the inlier set, then this file's DLT on the inliers, twice."""
    H0, m = cv2.findHomography(x1, x2, cv2.RANSAC, thr, maxIters=20000, confidence=0.9999)
    inl = m.ravel().astype(bool)
    H = H0
    for _ in range(2):
        H = dlt_homography(x1[inl], x2[inl])
        inl = np.linalg.norm(apply_h(H, x1) - x2, axis=1) < thr
    err = np.linalg.norm(apply_h(H, x1[inl]) - x2[inl], axis=1)
    return H, inl, {"rms_px": float(np.sqrt(np.mean(err ** 2))), "median_px": float(np.median(err)),
                    "opencv_vs_own_max_px": float(np.max(np.linalg.norm(apply_h(H0, x1[inl]) - apply_h(H, x1[inl]), axis=1)))}


def decompose_homography(H, K, x1=None, x2=None):
    """Planar homography -> (R, t/d, n):

    Convention: X2 = R X1 + t, the plane is n^T X1 = d in camera 1, H_L = K^-1 H K = R + (t/d) n^T.
    With pixel pairs x1, x2 the sign of H_L is fixed (positive depths) and solutions whose plane would be
    behind camera 1 (n^T x1 <= 0) are dropped; normally two physically possible solutions remain.
    Returns (solutions, info); each solution is a dict R, t (= t/d), n, visible (fraction of points with n^T x1 > 0).
    """
    Ki = np.linalg.inv(K)
    HL = Ki @ H @ K
    sv = np.linalg.svd(HL, compute_uv=False)
    HL = HL / sv[1]                                   # the middle singular value of R + t n^T / d is 1
    m1 = m2 = None
    if x1 is not None:
        m1 = (Ki @ np.c_[x1, np.ones(len(x1))].T).T
        m2 = (Ki @ np.c_[x2, np.ones(len(x2))].T).T
        if np.median(np.einsum("ij,ij->i", m2, (HL @ m1.T).T)) < 0:
            HL = -HL                                  # lambda2 x2 = H_L lambda1 x1 with both depths positive
    w, V = np.linalg.eigh(HL.T @ HL)
    o = np.argsort(w)[::-1]
    s1, s2, s3 = w[o]
    v1, v2, v3 = V[:, o[0]], V[:, o[1]], V[:, o[2]]
    info = {"H_L": HL, "sigma_sq": [float(s1), float(s2), float(s3)]}
    if s1 - s3 < 1e-10:                               # H_L is a rotation: no translation, plane unobservable
        return [{"R": HL, "t": np.zeros(3), "n": np.array([0, 0, 1.0]), "visible": 1.0}], info
    a, b, c = np.sqrt(max(1 - s3, 0)), np.sqrt(max(s1 - 1, 0)), np.sqrt(s1 - s3)
    sols = []
    for u in ((a * v1 + b * v3) / c, (a * v1 - b * v3) / c):
        U = np.column_stack([v2, u, np.cross(v2, u)])
        W = np.column_stack([HL @ v2, HL @ u, np.cross(HL @ v2, HL @ u)])
        R = W @ U.T
        n = np.cross(v2, u)
        t = (HL - R) @ n
        for sgn in (1, -1):
            sols.append({"R": R, "t": sgn * t, "n": sgn * n})
    for s in sols:
        s["visible"] = float(np.mean(m1 @ s["n"] > 0)) if m1 is not None else (1.0 if s["n"][2] > 0 else 0.0)
    info["all"] = len(sols)
    return [s for s in sols if s["visible"] > 0.5], info


def angle_deg(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def select_consistent(cands):
    """cands: {view: [solutions]}. The plane is one plane: pick one solution per view so the normals agree best."""
    keys = list(cands)
    scored = []
    for combo in itertools.product(*[range(len(cands[k])) for k in keys]):
        ns = [cands[k][i]["n"] for k, i in zip(keys, combo)]
        spread = np.mean([angle_deg(p, q) for p, q in itertools.combinations(ns, 2)]) if len(ns) > 1 else 0.0
        scored.append((spread, combo))
    scored.sort()
    best = dict(zip(keys, scored[0][1]))
    runner = scored[1][0] if len(scored) > 1 else None
    return best, float(scored[0][0]), (None if runner is None else float(runner))


# -----------------------------------------------------------------------------------------------
# tracks, triangulation
# -----------------------------------------------------------------------------------------------
def build_tracks(pair_matches):
    """Chain pairwise matches {(i, j): (M, 2)} into tracks {view: keypoint}; drop tracks that hit a photo twice."""
    parent = {}

    def find(a):
        root = a
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(a, a) != root:
            parent[a], a = root, parent[a]
        return root

    for (i, j), mm in pair_matches.items():
        for a, b in mm:
            ra, rb = find((i, int(a))), find((j, int(b)))
            if ra != rb:
                parent[ra] = rb
    groups = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    for (i, j), mm in pair_matches.items():          # roots that never became children
        for a, b in mm:
            r = find((i, int(a)))
            groups.setdefault(r, [])
    tracks = []
    for r, members in groups.items():
        nodes = set(members) | {r}
        views = [n[0] for n in nodes]
        if len(nodes) >= 2 and len(set(views)) == len(views):
            tracks.append({v: k for v, k in nodes})
    return tracks


def triangulate(obs, poses, K):
    """Linear N-view triangulation. obs: list of (view, (x, y)); poses: {view: (R, t)}."""
    Ki = np.linalg.inv(K)
    A = []
    for v, xy in obs:
        R, t = poses[v]
        P = np.c_[R, t]
        m = Ki @ np.array([xy[0], xy[1], 1.0])
        A.append(m[0] * P[2] - P[0])
        A.append(m[1] * P[2] - P[1])
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


def project(X, R, t, K):
    Xc = (R @ np.atleast_2d(X).T).T + t
    x = (K @ Xc.T).T
    return x[:, :2] / x[:, 2:3], Xc[:, 2]


# -----------------------------------------------------------------------------------------------
# bundle adjustment
# -----------------------------------------------------------------------------------------------
def bundle_adjust(poses, X, ov, op, oxy, K, ref, gauge):
    """Minimize the reprojection error over all poses (ref fixed) and points.

    The scale is fixed by holding |t_gauge| at its starting value; the reference camera stays at R = I, t = 0.
    """
    free = [v for v in sorted(poses) if v != ref]
    col = {v: 6 * i for i, v in enumerate(free)}
    npnt = len(X)
    s0 = float(np.linalg.norm(poses[gauge][1]))
    p0 = np.concatenate([np.r_[cv2.Rodrigues(poses[v][0])[0].ravel(), poses[v][1]] for v in free] + [X.ravel()])
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def unpack(p):
        Rs, ts = {ref: np.eye(3)}, {ref: np.zeros(3)}
        for v in free:
            q = p[col[v]:col[v] + 6]
            Rs[v], ts[v] = cv2.Rodrigues(q[:3])[0], q[3:]
        return Rs, ts, p[6 * len(free):].reshape(npnt, 3)

    def fun(p):
        Rs, ts, P = unpack(p)
        out = np.empty((len(ov), 2))
        for v in poses:
            s = ov == v
            Xc = P[op[s]] @ Rs[v].T + ts[v]
            out[s, 0] = fx * Xc[:, 0] / Xc[:, 2] + cx - oxy[s, 0]
            out[s, 1] = fy * Xc[:, 1] / Xc[:, 2] + cy - oxy[s, 1]
        g = 100.0 * (np.linalg.norm(ts[gauge]) - s0)
        return np.r_[out.ravel(), g]

    m = 2 * len(ov) + 1
    A = lil_matrix((m, len(p0)), dtype=int)
    rows = np.arange(len(ov))
    for k in range(3):
        A[2 * rows, 6 * len(free) + 3 * op + k] = 1
        A[2 * rows + 1, 6 * len(free) + 3 * op + k] = 1
    for i, v in enumerate(ov):
        if v != ref:
            A[2 * i, col[v]:col[v] + 6] = 1
            A[2 * i + 1, col[v]:col[v] + 6] = 1
    A[m - 1, col[gauge] + 3:col[gauge] + 6] = 1
    r0 = fun(p0)[:-1].reshape(-1, 2)
    res = least_squares(fun, p0, jac_sparsity=A, loss="soft_l1", f_scale=BA_LOSS_PX, x_scale="jac",
                        method="trf", max_nfev=1000, xtol=1e-8, ftol=1e-8)
    Rs, ts, P = unpack(res.x)
    r1 = fun(res.x)[:-1].reshape(-1, 2)
    return {v: (Rs[v], ts[v]) for v in poses}, P, np.linalg.norm(r0, axis=1), np.linalg.norm(r1, axis=1), res


# -----------------------------------------------------------------------------------------------
# boundary
# -----------------------------------------------------------------------------------------------
def fit_line_robust(p):
    """Total least squares line through points, with 3 rounds of trimming at 2.5 robust sigma."""
    keep = np.ones(len(p), bool)
    def fit(k):
        c = p[k].mean(axis=0)
        d = np.linalg.svd(p[k] - c)[2][0]
        return c, d, (p - c) @ np.array([-d[1], d[0]])

    for _ in range(4):
        c, d, r = fit(keep)
        sig = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        new = np.abs(r) < max(2.5 * sig, 0.6)
        if new.sum() < 5:
            break
        keep = new
    c, d, r = fit(keep)
    return c, d, r, keep


def intersect(c1, d1, c2, d2):
    a, b = np.linalg.solve(np.column_stack([d1, -d2]), c2 - c1)
    return c1 + a * d1


def refine_quad(img, quad, search=EDGE_SEARCH, sigma=EDGE_SIGMA):
    """Fit a straight line to the strongest color edge near each marked side; corners = line intersections."""
    sm = np.stack([gaussian_filter(img[:, :, k].astype(np.float32), sigma) for k in range(3)], axis=-1)
    ss = np.arange(-search, search + 1e-9, 0.5)
    lines, edges = [], []
    for e in range(4):
        a, b = quad[e], quad[(e + 1) % 4]
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        nrm = np.array([-u[1], u[0]])
        ts = np.arange(0.12 * L, 0.88 * L, 3.0)
        pts = a + ts[:, None, None] * u + ss[None, :, None] * nrm            # T x S x 2
        prof = np.stack([map_coordinates(sm[:, :, k], [pts[..., 1], pts[..., 0]], order=1, mode="nearest")
                         for k in range(3)], axis=-1)                       # T x S x 3
        g = np.linalg.norm(np.gradient(prof, 0.5, axis=1), axis=2)          # color gradient along the normal
        k = np.clip(np.argmax(g[:, 1:-1], axis=1) + 1, 1, len(ss) - 2)
        gi = np.arange(len(ts))
        g0, gm, gp = g[gi, k], g[gi, k - 1], g[gi, k + 1]
        den = gm - 2 * g0 + gp
        off = np.where(np.abs(den) > 1e-9, 0.5 * (gm - gp) / den, 0.0)
        s_hat = ss[k] + np.clip(off, -0.5, 0.5) * 0.5
        ep = a + ts[:, None] * u + s_hat[:, None] * nrm
        c, d, r, keep = fit_line_robust(ep)
        lines.append((c, d))
        edges.append({"samples": int(len(ts)), "inlier_fraction": float(keep.mean()),
                      "rms_px": float(np.sqrt(np.mean(r[keep] ** 2))), "points": ep, "keep": keep,
                      "median_gradient": float(np.median(g0))})
    refined = np.array([intersect(*lines[(i - 1) % 4], *lines[i]) for i in range(4)])
    shift = np.linalg.norm(refined - quad, axis=1)
    ok = (shift < CORNER_MAX_SHIFT) & np.array([edges[(i - 1) % 4]["inlier_fraction"] > 0.5 and
                                                edges[i]["inlier_fraction"] > 0.5 for i in range(4)])
    final = np.where(ok[:, None], refined, quad)
    return final, {"shift_px": shift, "accepted": ok, "edges": edges, "lines": lines}


# -----------------------------------------------------------------------------------------------
# frame, scale, angles
# -----------------------------------------------------------------------------------------------
def world_frame(corners_ref, n, cen, cam_ref_centre, width_cm):
    """z = 0 is the plane fitted to the points (normal n through cen), z towards the cameras; origin = the
    bottom-left corner dropped onto that plane; x along the bottom/top edges; scale from the known width."""
    if n @ (cam_ref_centre - corners_ref.mean(axis=0)) < 0:
        n = -n
    bl, br, tr, tl = corners_ref
    xd = (br - bl) + (tr - tl)
    xd = xd - (xd @ n) * n
    xax = xd / np.linalg.norm(xd)
    yax = np.cross(n, xax)
    M = np.column_stack([xax, yax, n])               # columns: world axes in the reference camera frame
    o = bl - ((bl - cen) @ n) * n                    # bottom-left corner, on the plane
    local = (corners_ref - o) @ M                    # units of d
    width_units = 0.5 * (np.linalg.norm(local[1, :2] - local[0, :2]) + np.linalg.norm(local[2, :2] - local[3, :2]))
    s = width_cm / width_units
    return M, o, s


def to_world(Xref, M, o, s):
    return s * (np.atleast_2d(Xref) - o) @ M


def camera_in_world(R, t, M, o, s):
    """Camera j: X_cam = R X_ref + t (units d) -> X_cam(cm) = R_wc X_w + t_wc."""
    R_wc = R @ M
    t_wc = s * (R @ o + t)
    return R_wc, t_wc, -R_wc.T @ t_wc


def angles(R_wc, C_w, centre_w):
    """Yaw (turned right +), pitch (tilted down +), roll (right side up +), obliquity to the panel normal."""
    a = R_wc.T @ np.array([0, 0, 1.0])               # optical axis in the world
    xc = R_wc.T @ np.array([1.0, 0, 0])              # camera's right
    yaw = np.degrees(np.arctan2(a[0], -a[2]))
    pitch = np.degrees(np.arcsin(np.clip(-a[1], -1, 1)))
    roll = np.degrees(np.arcsin(np.clip(xc[1], -1, 1)))
    view = centre_w - C_w
    return {"yaw_deg": float(yaw), "pitch_down_deg": float(pitch), "roll_deg": float(roll),
            "axis_to_normal_deg": angle_deg(-a, np.array([0, 0, 1.0])),
            "view_angle_deg": float(angle_deg(-view, np.array([0, 0, 1.0]))),
            "distance_to_centre_cm": float(np.linalg.norm(view))}


# -----------------------------------------------------------------------------------------------
# the pipeline
# -----------------------------------------------------------------------------------------------
def pair_stage(views, K):
    """Features and pairwise matches/homographies for every pair (done once, shared by the leave-one-out runs)."""
    feats = {}
    for v in views:
        m = object_mask(v["gray"].shape, v["marked_und"])
        feats[v["id"]] = detect(v["gray"], m)
    pairs = {}
    ids = [v["id"] for v in views]
    for i, j in itertools.combinations(ids, 2):
        (x1, d1), (x2, d2) = feats[i], feats[j]
        mm = match(d1, d2)
        H, inl, st = fit_homography(x1[mm[:, 0]], x2[mm[:, 1]])
        pairs[(i, j)] = {"matches": mm, "H": H, "inliers": inl, "stats": st}
    return feats, pairs


def reconstruct(views, K, feats, pairs, ids, ref, width_cm, verbose=False):
    vmap = {v["id"]: v for v in views}
    others = [i for i in ids if i != ref]

    # step 4: pose of every photo relative to the reference, from the homography ref -> j
    cands, dec_info = {}, {}
    for j in others:
        key, flip = ((ref, j), False) if (ref, j) in pairs else ((j, ref), True)
        p = pairs[key]
        mm = p["matches"][p["inliers"]]
        xa, xb = feats[key[0]][0][mm[:, 0]], feats[key[1]][0][mm[:, 1]]
        if flip:
            H, x1, x2 = np.linalg.inv(p["H"]), xb, xa
        else:
            H, x1, x2 = p["H"], xa, xb
        sols, info = decompose_homography(H / H[2, 2], K, x1, x2)
        cands[j], dec_info[j] = sols, info
    # step 5: tracks (inlier matches between photos in this subset)
    pm = {}
    for (i, j), p in pairs.items():
        if i in ids and j in ids:
            pm[(i, j)] = p["matches"][p["inliers"]]
    tracks = build_tracks(pm)
    track_obs = [[(v, feats[v][0][k]) for v, k in tr.items()] for tr in tracks]

    # which decomposition per photo: the plane normals must agree, and the tracks seen in 3+ photos must
    # triangulate consistently (only the right combination of poses does both)
    choice, spread, runner = select_consistent(cands)
    combos = []
    multi = [o for o in track_obs if len(o) >= 3]
    for combo in itertools.product(*[range(len(cands[k])) for k in others]):
        ps = {ref: (np.eye(3), np.zeros(3))}
        ps.update({k: (cands[k][i]["R"], cands[k][i]["t"]) for k, i in zip(others, combo)})
        errs = []
        for o in multi:
            X = triangulate(o, ps, K)
            errs += [float(np.linalg.norm(project(X, *ps[v], K)[0][0] - xy)) for v, xy in o]
        ns = [cands[k][i]["n"] for k, i in zip(others, combo)]
        sp = np.mean([angle_deg(a, b) for a, b in itertools.combinations(ns, 2)]) if len(ns) > 1 else 0.0
        combos.append({"choice": dict(zip(others, combo)), "normal_spread_deg": float(sp),
                       "median_reprojection_px": float(np.median(errs)) if errs else None})
    by_reproj = min(combos, key=lambda c: c["median_reprojection_px"] if c["median_reprojection_px"] is not None else 1e9)
    agree = by_reproj["choice"] == choice
    choice = by_reproj["choice"] if multi else choice
    poses = {ref: (np.eye(3), np.zeros(3))}
    for j in others:
        s = cands[j][choice[j]]
        poses[j] = (s["R"], s["t"])
    n_init = np.mean([cands[j][choice[j]]["n"] for j in others], axis=0)
    n_init /= np.linalg.norm(n_init)

    # triangulate every track with the starting poses
    Xs, obs = [], []
    for o in track_obs:
        X = triangulate(o, poses, K)
        ok = True
        for v, xy in o:
            pr, z = project(X, *poses[v], K)
            if z[0] <= 0 or np.linalg.norm(pr[0] - xy) > TRI_MAX_PX:
                ok = False
                break
        if ok:
            Xs.append(X)
            obs.append(o)
    X0 = np.array(Xs)
    ov = np.array([v for o in obs for v, _ in o])
    op = np.array([i for i, o in enumerate(obs) for _ in o])
    oxy = np.array([xy for o in obs for _, xy in o])

    # step 6: bundle adjustment
    gauge = others[0]
    poses_ba, X, r0, r1, res = bundle_adjust(poses, X0, ov, op, oxy, K, ref, gauge)
    good_pt = np.ones(len(X), bool)
    np.logical_and.at(good_pt, op, r1 < INLIER_PX)

    # plane fit to the points (not imposed during the adjustment)
    P = X[good_pt]
    cen = P.mean(axis=0)
    n = np.linalg.svd(P - cen)[2][-1]
    if n @ (np.zeros(3) - cen) < 0:
        n = -n

    # step 7: boundary in every photo, triangulated with the adjusted cameras
    quads, refine_info = {}, {}
    for v in ids:
        q, info = refine_quad(vmap[v]["img"], vmap[v]["marked_und"])
        quads[v], refine_info[v] = q, info
    corners3 = np.array([triangulate([(v, quads[v][c]) for v in ids], poses_ba, K) for c in range(4)])
    corner_res = {v: np.linalg.norm(project(corners3, *poses_ba[v], K)[0] - quads[v], axis=1) for v in ids}

    # step 8: frame and scale
    M, o, s = world_frame(corners3, n, cen, np.zeros(3), width_cm)
    if M[:, 2] @ n < 0:
        n = -n
    Pw = to_world(X, M, o, s)
    plane_off = (P - cen) @ n * s * 10.0              # mm
    corners_w = to_world(corners3, M, o, s)
    cams = {}
    for v in ids:
        R_wc, t_wc, Cw = camera_in_world(*poses_ba[v], M, o, s)
        cams[v] = {"R_wc": R_wc, "t_wc": t_wc, "C": Cw}
    if verbose:
        print(f"  ref {ref}: {len(X)} points, BA rms {np.sqrt(np.mean(r1[r1 < INLIER_PX] ** 2)):.3f} px, scale {s:.2f} cm/d")
    return {"ids": ids, "ref": ref, "cands": cands, "choice": choice, "spread": spread, "runner": runner,
            "dec_info": dec_info, "n_init": n_init, "combos": combos, "criteria_agree": bool(agree), "poses0": poses, "poses": poses_ba, "tracks": len(tracks),
            "X0": X0, "X": X, "Xw": Pw, "good_pt": good_pt, "ov": ov, "op": op, "oxy": oxy, "r0": r0, "r1": r1,
            "ba": res, "n": n, "plane_off_mm": plane_off, "quads": quads, "refine": refine_info,
            "corners3": corners3, "corners_w": corners_w, "corner_res": corner_res, "M": M, "o": o, "s": s,
            "cams": cams, "gauge": gauge}


def dims(cw):
    bl, br, tr, tl = cw[:, :2]
    ang = []
    q = cw[:, :2]
    for i in range(4):
        a, b = q[(i - 1) % 4] - q[i], q[(i + 1) % 4] - q[i]
        ang.append(angle_deg(np.r_[a, 0], np.r_[b, 0]))
    return {"width_bottom_cm": float(np.linalg.norm(br - bl)), "width_top_cm": float(np.linalg.norm(tr - tl)),
            "height_left_cm": float(np.linalg.norm(tl - bl)), "height_right_cm": float(np.linalg.norm(tr - br)),
            "diag_1_cm": float(np.linalg.norm(tr - bl)), "diag_2_cm": float(np.linalg.norm(tl - br)),
            "corner_angles_deg": [float(a) for a in ang], "corner_z_mm": [float(z * 10) for z in cw[:, 2]]}


def rectify(img, R_wc, t_wc, K, W, H, ppcm=20, margin=1.0):
    """Front-on view of the plane z = 0: rectified pixel -> world (X, Y, 0) cm -> photo, H = K [r1 r2 t]."""
    S = np.array([[1.0 / ppcm, 0, -margin], [0, -1.0 / ppcm, H + margin], [0, 0, 1]])
    Hw = K @ np.column_stack([R_wc[:, 0], R_wc[:, 1], t_wc])
    size = (int(round((W + 2 * margin) * ppcm)), int(round((H + 2 * margin) * ppcm)))
    return cv2.warpPerspective(img, Hw @ S, size, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)


def rectified_agreement(views, cams, ref, K, W, H, ppcm=20, margin=1.0, save_dir=None):
    """Rectify every photo with its own recovered camera; measure how far each lands from the reference's."""
    rect = {}
    for v in views:
        c = cams[v["id"]]
        rect[v["id"]] = rectify(v["img"], c["R_wc"], c["t_wc"], K, W, H, ppcm, margin)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, v["id"] + ".jpg"), rect[v["id"]], [cv2.IMWRITE_JPEG_QUALITY, 90])
    m = int(round((margin + 1.5) * ppcm))             # compare the inside of the panel only
    g = {k: cv2.cvtColor(r, cv2.COLOR_BGR2GRAY).astype(np.float32)[m:-m, m:-m] for k, r in rect.items()}
    win = cv2.createHanningWindow(g[ref].shape[::-1], cv2.CV_32F)
    out = {}
    for k in g:
        if k == ref:
            continue
        (dx, dy), resp = cv2.phaseCorrelate(g[ref], g[k], win)
        a, b = g[ref] - g[ref].mean(), g[k] - g[k].mean()
        out[k] = {"shift_mm": [float(dx * 10 / ppcm), float(dy * 10 / ppcm)],
                  "shift_norm_mm": float(np.hypot(dx, dy) * 10 / ppcm), "response": float(resp),
                  "ncc": float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))}
    return out


def pnp_check(views, quads, K, W, H):
    """Each camera from its own photo alone: perspective-n-point on the four corners of the known rectangle."""
    obj = np.array([[0, 0, 0], [W, 0, 0], [W, H, 0], [0, H, 0]], float)
    out = {}
    for v in views:
        ok, r, t = cv2.solvePnP(obj, quads[v["id"]].reshape(-1, 1, 2), K, None, flags=cv2.SOLVEPNP_IPPE)
        R = cv2.Rodrigues(r)[0]
        pr = cv2.projectPoints(obj, r, t, K, None)[0].reshape(-1, 2)
        out[v["id"]] = {"C": (-R.T @ t).ravel(), "R_wc": R, "rms_px": float(np.sqrt(np.mean(np.sum((pr - quads[v["id"]]) ** 2, axis=1))))}
    return out


def essential_check(feats, pairs, K, a, b, R_h):
    """The essential matrix (5-point + RANSAC) on the same matches, compared with the homography's rotation."""
    p = pairs[(a, b)] if (a, b) in pairs else None
    if p is None:
        return None
    mm = p["matches"]
    x1, x2 = feats[a][0][mm[:, 0]], feats[b][0][mm[:, 1]]
    out = []
    for seed in range(5):
        cv2.setRNGSeed(seed)
        E, m = cv2.findEssentialMat(x1, x2, K, cv2.RANSAC, 0.999, 1.0)
        if E is None:
            continue
        E = E[:3]
        _, R, t, _ = cv2.recoverPose(E, x1, x2, K, mask=m.copy())
        out.append({"seed": seed, "inliers": int(m.sum()), "rotation_diff_deg": rot_angle_deg(R @ R_h.T)})
    return out


def run(verbose=True):
    cfg, cal, K, dist = load_inputs()
    W, Hh = cfg["object"]["width_cm"], cfg["object"]["height_cm"]
    views = load_views(cfg, K, dist, save_dir=os.path.join(OUT, "undistorted"))
    ids = [v["id"] for v in views]
    ref = cfg["reference_view"]
    feats, pairs = pair_stage(views, K)
    if verbose:
        for (i, j), p in pairs.items():
            print(f"  {i}-{j}: {len(p['matches'])} matches, {int(p['inliers'].sum())} homography inliers, "
                  f"rms {p['stats']['rms_px']:.2f} px")
    full = reconstruct(views, K, feats, pairs, ids, ref, W, verbose)

    # leave one photo out
    loo = {}
    for drop in ids:
        sub = [i for i in ids if i != drop]
        r = reconstruct(views, K, feats, pairs, sub, ref if ref in sub else "D", W)
        d = dims(r["corners_w"])
        loo[drop] = {"ref": r["ref"], "height_left_cm": d["height_left_cm"], "height_right_cm": d["height_right_cm"],
                     "cams": {v: r["cams"][v]["C"] for v in sub}}

    pnp = pnp_check(views, full["quads"], K, W, Hh)
    full["rectified"] = rectified_agreement(views, full["cams"], ref, K, W, Hh, save_dir=os.path.join(OUT, "rectified"))
    ess = essential_check(feats, pairs, K, "A", "D", full["poses"]["D"][0]) if ref == "A" else None

    # opencv's decomposition as a cross-check of decompose_homography()
    cvx = {}
    for j in [i for i in ids if i != ref]:
        key = (ref, j) if (ref, j) in pairs else (j, ref)
        H = pairs[key]["H"] if key == (ref, j) else np.linalg.inv(pairs[key]["H"])
        _, Rs, ts, ns = cv2.decomposeHomographyMat(H / H[2, 2], K)
        mine = full["cands"][j][full["choice"][j]]
        best = min(range(len(Rs)), key=lambda k: rot_angle_deg(Rs[k] @ mine["R"].T) + angle_deg(ns[k].ravel(), mine["n"]))
        cvx[j] = {"rotation_diff_deg": rot_angle_deg(Rs[best] @ mine["R"].T),
                  "normal_diff_deg": angle_deg(ns[best].ravel(), mine["n"]),
                  "t_over_d_diff": float(np.linalg.norm(ts[best].ravel() - mine["t"]))}
    return cfg, cal, K, dist, views, feats, pairs, full, loo, pnp, ess, cvx


def summarise(cfg, cal, K, views, feats, pairs, full, loo, pnp, ess, cvx):
    W, Hh = cfg["object"]["width_cm"], cfg["object"]["height_cm"]
    ids = full["ids"]
    vmap = {v["id"]: v for v in views}
    d = dims(full["corners_w"])
    centre_w = full["corners_w"].mean(axis=0)
    r1, r0 = full["r1"], full["r0"]
    inl = r1 < INLIER_PX
    cams = []
    for v in ids:
        c = full["cams"][v]
        meas = np.array([vmap[v]["measured"][k] for k in ("right", "up", "back")])
        R_wc, t_wc, Cw = c["R_wc"], c["t_wc"], c["C"]
        rvec = cv2.Rodrigues(R_wc)[0].ravel()
        sel = full["ov"] == v
        e = Cw - meas
        cams.append({
            "id": v, "file": vmap[v]["file"], "original_name": vmap[v]["original_name"],
            "position_cm": Cw.tolist(), "measured_cm": meas.tolist(), "error_cm": e.tolist(),
            "error_norm_cm": float(np.linalg.norm(e)),
            "R_world_to_camera": R_wc.tolist(), "t_world_to_camera_cm": t_wc.tolist(), "rvec": rvec.tolist(),
            "R_ref_to_camera": full["poses"][v][0].tolist(), "t_ref_to_camera_d": full["poses"][v][1].tolist(),
            **angles(R_wc, Cw, centre_w),
            "observations": int(sel.sum()), "ba_rms_px": float(np.sqrt(np.mean(r1[sel & inl] ** 2))),
            "ba_inlier_fraction": float(np.mean(inl[sel])),
            "pnp_position_cm": pnp[v]["C"].tolist(), "pnp_rms_px": pnp[v]["rms_px"],
            "pnp_vs_sfm_cm": float(np.linalg.norm(pnp[v]["C"] - Cw)),
            "pnp_error_norm_cm": float(np.linalg.norm(pnp[v]["C"] - meas)),
            "pnp_angles": angles(pnp[v]["R_wc"], pnp[v]["C"], centre_w),
            "corners_marked_px": vmap[v]["marked_px"].tolist(),
            "corners_undistorted_marked_px": vmap[v]["marked_und"].tolist(),
            "corners_refined_px": full["quads"][v].tolist(),
            "corner_refine_shift_px": full["refine"][v]["shift_px"].tolist(),
            "corner_refine_accepted": [bool(x) for x in full["refine"][v]["accepted"]],
            "edge_fit": [{k: e2[k] for k in ("samples", "inlier_fraction", "rms_px", "median_gradient")}
                         for e2 in full["refine"][v]["edges"]],
            "corner_reprojection_px": full["corner_res"][v].tolist(),
        })
    pair_tab = []
    for (i, j), p in pairs.items():
        pair_tab.append({"pair": f"{i}-{j}", "keypoints": [len(feats[i][0]), len(feats[j][0])],
                         "matches": int(len(p["matches"])), "inliers": int(p["inliers"].sum()),
                         "inlier_fraction": float(p["inliers"].mean()), **p["stats"],
                         "H": (p["H"] / p["H"][2, 2]).tolist()})
    dec = {}
    for j, sols in full["cands"].items():
        dec[j] = {"sigma_sq": full["dec_info"][j]["sigma_sq"], "H_L": full["dec_info"][j]["H_L"].tolist(),
                  "solutions": [{"R": s["R"].tolist(), "t_over_d": s["t"].tolist(), "n": s["n"].tolist(),
                                 "rotation_deg": rot_angle_deg(s["R"]), "visible": s["visible"]} for s in sols],
                  "chosen": int(full["choice"][j]), "opencv_check": cvx[j]}
    # is the panel flat? fit z = c0 + c1 u^2 + c2 v^2 (u, v = -1..1 across the panel) to the points' offsets
    Pg = full["Xw"][full["good_pt"]]
    u, v = (Pg[:, 0] - W / 2) / (W / 2), (Pg[:, 1] - Hh / 2) / (Hh / 2)
    Aq = np.c_[np.ones(len(Pg)), u ** 2, v ** 2]
    cq, *_ = np.linalg.lstsq(Aq, Pg[:, 2] * 10, rcond=None)
    bulge = {"c0_mm": float(cq[0]), "c_across_mm": float(cq[1]), "c_up_mm": float(cq[2]),
             "rms_after_mm": float(np.sqrt(np.mean((Pg[:, 2] * 10 - Aq @ cq) ** 2))),
             "centre_minus_side_edges_mm": float(-cq[1]), "centre_minus_top_bottom_mm": float(-cq[2])}
    errs = np.array([c["error_norm_cm"] for c in cams])
    off = full["plane_off_mm"]
    hm = 0.5 * (d["height_left_cm"] + d["height_right_cm"])
    loo_out = {}
    for drop, r in loo.items():
        loo_out[drop] = {"ref": r["ref"], "height_cm": 0.5 * (r["height_left_cm"] + r["height_right_cm"]),
                         "camera_shift_cm": {v: float(np.linalg.norm(C - full["cams"][v]["C"])) for v, C in r["cams"].items()}}
    shifts = [x for r in loo_out.values() for x in r["camera_shift_cm"].values()]
    s = {
        "params": {"max_features": MAX_FEATURES, "ratio": RATIO, "mask_grow": MASK_GROW, "ransac_px": RANSAC_PX,
                   "ba_loss_px": BA_LOSS_PX, "inlier_px": INLIER_PX, "edge_search_px": EDGE_SEARCH,
                   "edge_sigma_px": EDGE_SIGMA, "corner_max_shift_px": CORNER_MAX_SHIFT, "reference_view": full["ref"],
                   "gauge_view": full["gauge"]},
        "object": cfg["object"], "frame": cfg["frame"],
        "intrinsics": {"K": K.tolist(), "dist_coeffs": cal["dist_coeffs"], "image_size": cal["image_size"],
                       "fx": cal["fx"], "fy": cal["fy"], "cx": cal["cx"], "cy": cal["cy"],
                       "calibration_rms_px": cal["rms_reprojection_error_px"], "fov_deg": cal["fov_deg"]},
        "pairs": pair_tab,
        "decomposition": dec,
        "normal_agreement_deg": full["spread"], "normal_agreement_runner_up_deg": full["runner"],
        "pose_combinations": full["combos"], "selection_criteria_agree": full["criteria_agree"],
        "tracks": {"chained": full["tracks"], "triangulated": int(len(full["X"])),
                   "observations": int(len(full["ov"])),
                   "by_length": {str(k): int(np.sum(np.bincount(full["op"]) == k)) for k in (2, 3, 4)}},
        "ba": {"rms_before_px": float(np.sqrt(np.mean(r0 ** 2))),
               "rms_after_px": float(np.sqrt(np.mean(r1[inl] ** 2))), "median_after_px": float(np.median(r1)),
               "inlier_fraction": float(inl.mean()), "evaluations": int(full["ba"].nfev),
               "status": full["ba"].message},
        "plane": {"points": int(full["good_pt"].sum()), "rms_mm": float(np.sqrt(np.mean(off ** 2))),
                  "p95_abs_mm": float(np.percentile(np.abs(off), 95)), "max_abs_mm": float(np.max(np.abs(off))),
                  "bulge": bulge,
                  "normal_change_from_init_deg": min(angle_deg(full["n"], full["n_init"]), 180 - angle_deg(full["n"], full["n_init"]))},
        "scale": {"cm_per_unit": float(full["s"]), "ref_distance_to_plane_cm": float(full["s"]),
                  "width_used_cm": W},
        "boundary": {"corners_cm": full["corners_w"].tolist(), **d,
                     "height_mean_cm": float(hm), "height_error_cm": float(hm - Hh),
                     "height_error_pct": float(100 * (hm - Hh) / Hh),
                     "corner_reprojection_rms_px": float(np.sqrt(np.mean(np.concatenate(list(full["corner_res"].values())) ** 2)))},
        "cameras": cams,
        "camera_error": {"rms_cm": float(np.sqrt(np.mean(errs ** 2))), "max_cm": float(errs.max()),
                         "median_cm": float(np.median(errs))},
        "pnp": {"rms_vs_sfm_cm": float(np.sqrt(np.mean([c["pnp_vs_sfm_cm"] ** 2 for c in cams]))),
                "rms_vs_tape_cm": float(np.sqrt(np.mean([c["pnp_error_norm_cm"] ** 2 for c in cams])))},
        "essential_check": ess,
        "rectified": {"ppcm": 20, "margin_cm": 1.0, "reference": full["ref"], "vs_reference": full["rectified"],
                      "max_shift_mm": float(max(r["shift_norm_mm"] for r in full["rectified"].values()))},
        "leave_one_out": loo_out,
        "leave_one_out_max_shift_cm": float(max(shifts)), "leave_one_out_median_shift_cm": float(np.median(shifts)),
        "leave_one_out_height_range_cm": [float(min(r["height_cm"] for r in loo_out.values())),
                                          float(max(r["height_cm"] for r in loo_out.values()))],
    }
    return s


def export(s, full, views, K, feats=None, pairs=None):
    os.makedirs(OUT, exist_ok=True)
    C.save_json(s, os.path.join(OUT, "sfm.json"))
    # submission file: just the cameras
    cam = {"_about": "Camera parameters for the four Part B photos. Intrinsics from the Module 2 calibration. "
                     "World frame: origin at the front panel's bottom-left corner, x right along its bottom edge, "
                     "y up, z out of the panel towards the cameras, in cm. X_camera = R X_world + t.",
           "intrinsics": s["intrinsics"],
           "cameras": [{k: c[k] for k in ("id", "original_name", "position_cm", "measured_cm", "error_cm",
                                          "R_world_to_camera", "t_world_to_camera_cm", "rvec", "yaw_deg",
                                          "pitch_down_deg", "roll_deg", "view_angle_deg", "distance_to_centre_cm")}
                       for c in s["cameras"]]}
    C.save_json(cam, os.path.join(OUT, "cameras.json"))
    # points with colors (from the first photo that saw each point), for the 3-D viewer and the PLY file
    vmap = {v["id"]: v for v in views}
    first = {}
    for v, p, xy in zip(full["ov"], full["op"], full["oxy"]):
        if p not in first:
            first[p] = (v, xy)
    cols = []
    for p in range(len(full["X"])):
        v, xy = first[p]
        b, g, r = vmap[v]["img"][int(round(xy[1])), int(round(xy[0]))]
        cols.append((int(r), int(g), int(b)))
    cols = np.array(cols)
    good = full["good_pt"]
    Pw, cg = full["Xw"][good], cols[good]
    with open(os.path.join(OUT, "points.ply"), "w") as fh:
        fh.write(f"ply\nformat ascii 1.0\ncomment Module 6 Part B, cm, origin at the panel's bottom-left corner\n"
                 f"element vertex {len(Pw)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(Pw, cg):
            fh.write(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}\n")
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(Pw), size=min(3000, len(Pw)), replace=False))
    # small crops of the undistorted photos around the box, for the web page's "click a point" check
    web = {}
    os.makedirs(os.path.join(OUT, "web"), exist_ok=True)
    for v in views:
        q = full["quads"][v["id"]]
        h, w = v["img"].shape[:2]
        x0, y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        mx, my = 0.12 * (x1 - x0), 0.08 * (y1 - y0)
        x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
        x1, y1 = int(min(w, x1 + mx)), int(min(h, y1 + my))
        sc = 720.0 / (y1 - y0)
        crop = cv2.resize(v["img"][y0:y1, x0:x1], (int(round((x1 - x0) * sc)), 720), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(OUT, "web", v["id"] + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
        web[v["id"]] = {"src": f"output/partB/web/{v['id']}.jpg", "x0": x0, "y0": y0, "scale": sc,
                        "w": int(crop.shape[1]), "h": int(crop.shape[0])}
    scene = {"points": np.round(Pw[pick], 2).tolist(), "colors": cg[pick].tolist(),
             "boundary": np.round(np.array(s["boundary"]["corners_cm"]), 2).tolist(),
             "object": s["object"],
             "cameras": [{"id": c["id"], "C": c["position_cm"], "measured": c["measured_cm"],
                          "R": c["R_world_to_camera"], "t": c["t_world_to_camera_cm"], "pnp": c["pnp_position_cm"],
                          "file": c["original_name"], "yaw": c["yaw_deg"], "pitch": c["pitch_down_deg"],
                          "roll": c["roll_deg"], "error": c["error_norm_cm"], "pnp_error": c["pnp_error_norm_cm"],
                          "corners": c["corners_refined_px"], "web": web[c["id"]]} for c in s["cameras"]],
             "K": K.tolist(), "image_size": s["intrinsics"]["image_size"]}
    C.save_json(scene, os.path.join(OUT, "scene.json"))
    # the edge samples and line fits (for the boundary figure)
    edges = {v: [{"points": e["points"].round(2).tolist(), "keep": e["keep"].tolist()} for e in full["refine"][v]["edges"]]
             for v in full["ids"]}
    C.save_json(edges, os.path.join(OUT, "edges.json"))
    # arrays for the figures: points, their observations and residuals, and the inlier matches of every pair
    arr = {"Xw": full["Xw"], "X_ref": full["X"], "good": full["good_pt"], "ov": full["ov"].astype("U1"),
           "op": full["op"], "oxy": full["oxy"], "res": full["r1"], "colors": cols}
    if feats is not None:
        for (i, j), p in pairs.items():
            mm = p["matches"][p["inliers"]]
            arr[f"pair_{i}{j}"] = np.c_[feats[i][0][mm[:, 0]], feats[j][0][mm[:, 1]]]
            mo = p["matches"][~p["inliers"]]
            arr[f"pairout_{i}{j}"] = np.c_[feats[i][0][mo[:, 0]], feats[j][0][mo[:, 1]]]
    np.savez_compressed(os.path.join(OUT, "arrays.npz"), **arr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    cfg, cal, K, dist, views, feats, pairs, full, loo, pnp, ess, cvx = run(not a.quiet)
    s = summarise(cfg, cal, K, views, feats, pairs, full, loo, pnp, ess, cvx)
    export(s, full, views, K, feats, pairs)
    if not a.quiet:
        b = s["boundary"]
        print(f"  plane rms {s['plane']['rms_mm']:.2f} mm; height {b['height_mean_cm']:.2f} cm "
              f"({b['height_error_pct']:+.1f} %); ref distance {s['scale']['ref_distance_to_plane_cm']:.1f} cm")
        for c in s["cameras"]:
            print(f"  {c['id']}: at ({c['position_cm'][0]:.1f}, {c['position_cm'][1]:.1f}, {c['position_cm'][2]:.1f}) cm, "
                  f"tape ({c['measured_cm'][0]:.0f}, {c['measured_cm'][1]:.0f}, {c['measured_cm'][2]:.1f}), "
                  f"off {c['error_norm_cm']:.1f} cm; PnP off {c['pnp_vs_sfm_cm']:.1f} cm; "
                  f"yaw {c['yaw_deg']:.0f}, down {c['pitch_down_deg']:.0f}, roll {c['roll_deg']:.1f}")


if __name__ == "__main__":
    main()
