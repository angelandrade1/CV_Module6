"""
README
------
Purpose
    Draws the Part B figures from what partB/sfm.py saved

    fig_partB_photos.png      the four photos (undistorted) with the recovered boundary and reprojected points
    fig_partB_matches.png     feature matches between A and B (hardest pair) and C and D, inliers of the homography
    fig_partB_scene.png       the reconstruction: points, boundary and cameras (3-D, from above, from the side),
                              recovered positions next to the tape measurements and the single-photo check
    fig_partB_boundary.png    every corner up close: fitted side lines, marked vs refined corner
    fig_partB_rectified.png   the panel seen front-on through each recovered camera
    fig_partB_flatness.png    how far each point is from the fitted plane: the panel bows out in the middle
    chart_partB_cameras.png   camera position errors: reconstruction vs tape, single photo vs tape, the two methods

Usage
    python partB/figures.py            # writes output/validation/fig_partB_*.png, chart_partB_*.png
    (validate.py calls this too)

Inputs   output/partB/sfm.json, arrays.npz, edges.json, undistorted/*.jpg, rectified/*.jpg
Outputs  output/validation/*partB*.png

Requirements: numpy, opencv-python, matplotlib
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M6 = os.path.dirname(HERE)
sys.path.insert(0, M6)
import m6_common as C  # noqa: E402
from m6_common import AQUA, AXIS, BLUE, GRID, INK, INK2, MUTED, ORANGE  # noqa: E402

PB = os.path.join(M6, "output", "partB")
OUT = os.path.join(M6, "output", "validation")


def load():
    s = json.load(open(os.path.join(PB, "sfm.json")))
    a = np.load(os.path.join(PB, "arrays.npz"))
    e = json.load(open(os.path.join(PB, "edges.json")))
    return s, a, e


def img(cid, kind="undistorted"):
    return C.rgb(cv2.imread(os.path.join(PB, kind, cid + ".jpg")))


def save(fig, name, dpi=130):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    import matplotlib.pyplot as plt
    plt.close(fig)


def style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def proj(cam, K, X):
    R, t = np.array(cam["R_world_to_camera"]), np.array(cam["t_world_to_camera_cm"])
    Xc = np.atleast_2d(X) @ R.T + t
    x = Xc @ K.T
    return x[:, :2] / x[:, 2:3]


def label(c):
    m = c["measured_cm"]
    return f"{c['id']}  ({c['original_name']}), tape: {m[0]:g} right, {m[1]:g} up, {m[2]:g} back (cm)"


def fig_photos(s, a):
    plt = C._plt()
    K = np.array(s["intrinsics"]["K"])
    fig, axs = plt.subplots(2, 2, figsize=(12, 9.4))
    Xw = a["Xw"][a["good"]]
    for ax, c in zip(axs.ravel(), s["cameras"]):
        ax.imshow(img(c["id"]))
        p = proj(c, K, Xw)
        ax.scatter(p[:, 0], p[:, 1], s=2.5, color=BLUE, lw=0, alpha=0.8, label="reconstructed points, reprojected")
        q = np.array(c["corners_refined_px"])
        qq = np.r_[q, q[:1]]
        ax.plot(qq[:, 0], qq[:, 1], color=AQUA, lw=1.6, label="boundary found in this photo")
        b = proj(c, K, np.array(s["boundary"]["corners_cm"]))
        ax.scatter(b[:, 0], b[:, 1], s=46, facecolor="none", edgecolor=ORANGE, lw=1.8,
                   label="3-D corners, reprojected")
        cx, cy = q[:, 0].mean(), q[:, 1].mean()
        span = max(np.ptp(q[:, 0]), np.ptp(q[:, 1])) * 0.75
        ax.set_xlim(cx - span * 1.25, cx + span * 1.25)
        ax.set_ylim(cy + span, cy - span)
        ax.set_title(label(c), fontsize=9.5)
        ax.axis("off")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, markerscale=2.5)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save(fig, "fig_partB_photos.png", 110)


def fig_matches(s, a):
    plt = C._plt()
    fig, axs = plt.subplots(2, 1, figsize=(12, 8.6))
    tab = {p["pair"]: p for p in s["pairs"]}
    rng = np.random.default_rng(0)
    for ax, (i, j) in zip(axs, (("A", "B"), ("C", "D"))):
        I, J = img(i), img(j)
        h = max(I.shape[0], J.shape[0])
        canvas = np.full((h, I.shape[1] + J.shape[1], 3), 255, np.uint8)
        canvas[:I.shape[0], :I.shape[1]] = I
        canvas[:J.shape[0], I.shape[1]:] = J
        ax.imshow(canvas)
        inl, out = a[f"pair_{i}{j}"], a[f"pairout_{i}{j}"]
        for arr, col, n, lw in ((out, ORANGE, 25, 0.6), (inl, AQUA, 70, 0.8)):
            sel = arr[rng.choice(len(arr), min(n, len(arr)), replace=False)]
            for x1, y1, x2, y2 in sel:
                ax.plot([x1, x2 + I.shape[1]], [y1, y2], color=col, lw=lw, alpha=0.85)
        ax.plot([], [], color=AQUA, lw=1.5, label="on the panel's homography (inlier)")
        ax.plot([], [], color=ORANGE, lw=1.5, label="rejected by RANSAC")
        p = tab[f"{i}-{j}"]
        ax.set_title(f"{i} and {j}: {p['matches']} matches, {p['inliers']} fit one homography "
                     f"({100 * p['inlier_fraction']:.0f} %), {p['rms_px']:.2f} px RMS (some of each shown)", fontsize=10)
        ax.set_ylim(1650, 250)
        ax.axis("off")
        ax.legend(loc="lower center", ncol=2, frameon=True, fontsize=8.5, facecolor="white", edgecolor=AXIS)
    fig.tight_layout()
    save(fig, "fig_partB_matches.png", 100)


def frustum(cam, K, size, depth=6.0):
    R, t = np.array(cam["R_world_to_camera"]), np.array(cam["t_world_to_camera_cm"])
    Cw = -R.T @ t
    w, h = size
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float)
    rays = (np.linalg.inv(K) @ corners.T).T * depth
    return Cw, Cw + rays @ R


def fig_scene(s, a):
    plt = C._plt()
    K = np.array(s["intrinsics"]["K"])
    size = (s["intrinsics"]["image_size"]["width"], s["intrinsics"]["image_size"]["height"])
    Xw, col = a["Xw"][a["good"]], a["colors"][a["good"]] / 255.0
    bnd = np.array(s["boundary"]["corners_cm"])
    bb = np.r_[bnd, bnd[:1]]
    fig = plt.figure(figsize=(14.5, 5.2))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.scatter(Xw[:, 0], Xw[:, 2], Xw[:, 1], c=col, s=3, depthshade=False)
    ax.plot(bb[:, 0], bb[:, 2], bb[:, 1], color=INK, lw=1.6)
    for c in s["cameras"]:
        Cw, fr = frustum(c, K, size)
        for k in range(4):
            ax.plot([Cw[0], fr[k, 0]], [Cw[2], fr[k, 2]], [Cw[1], fr[k, 1]], color=BLUE, lw=1)
        ff = np.r_[fr, fr[:1]]
        ax.plot(ff[:, 0], ff[:, 2], ff[:, 1], color=BLUE, lw=1)
        m = c["measured_cm"]
        ax.scatter([m[0]], [m[2]], [m[1]], marker="x", color=ORANGE, s=40)
        ax.text(Cw[0], Cw[2], Cw[1] + 3, c["id"], color=INK, fontsize=9)
    ax.set_xlabel("x, right (cm)", labelpad=2)
    ax.set_ylabel("z, out (cm)", labelpad=2)
    ax.set_zlabel("y, up (cm)", labelpad=2)
    ax.view_init(elev=22, azim=-62)
    ax.set_box_aspect((60, 65, 55))
    ax.set_title("Reconstruction and cameras (blue)", fontsize=10)
    for k, (title, i, j, xl, yl) in enumerate((("From above", 0, 2, "x, right (cm)", "z, out from the panel (cm)"),
                                               ("From the side", 2, 1, "z, out from the panel (cm)", "y, up (cm)"))):
        b = fig.add_subplot(1, 3, k + 2)
        b.plot(bb[:, i], bb[:, j], color=INK, lw=2.2, label="panel (reconstructed)")
        for n, c in enumerate(s["cameras"]):
            Cw, p, m = c["position_cm"], c["pnp_position_cm"], c["measured_cm"]
            b.plot([Cw[i], m[i]], [Cw[j], m[j]], color=MUTED, lw=0.8, zorder=1)
            b.scatter(Cw[i], Cw[j], color=BLUE, s=48, zorder=3, label="recovered (structure from motion)" if n == 0 else None)
            b.scatter(p[i], p[j], color=AQUA, s=22, zorder=4, marker="D", label="from its own photo (PnP)" if n == 0 else None)
            b.scatter(m[i], m[j], color=ORANGE, s=60, marker="x", zorder=2, lw=2, label="tape measure" if n == 0 else None)
            Rw = np.array(c["R_world_to_camera"])
            ax_dir = Rw.T @ np.array([0, 0, 1.0])
            b.annotate("", xy=(Cw[i] + 9 * ax_dir[i], Cw[j] + 9 * ax_dir[j]), xytext=(Cw[i], Cw[j]),
                       arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1))
            b.text(Cw[i] - 2.5, Cw[j] + 2.2, c["id"], fontsize=9.5, color=INK, ha="right", fontweight="bold")
        b.set_xlabel(xl)
        b.set_ylabel(yl)
        b.set_aspect("equal")
        style(b, "both")
        b.set_title(title + " (arrow: viewing direction)", fontsize=10)
        if k == 0:
            b.set_ylim(-5, 66)
            b.set_xlim(-32, 40)
        else:
            b.set_xlim(-5, 66)
            b.set_ylim(-3, 56)
    h, l = fig.axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=4)
    save(fig, "fig_partB_scene.png", 120)


def fig_boundary(s, e):
    plt = C._plt()
    names = ["bottom-left", "bottom-right", "top-right", "top-left"]
    fig, axs = plt.subplots(4, 4, figsize=(11, 11.4))
    r = 45
    for row, c in enumerate(s["cameras"]):
        I = img(c["id"])
        q = np.array(c["corners_refined_px"])
        mk = np.array(c["corners_undistorted_marked_px"])
        lines = []
        for ed in e[c["id"]]:
            P = np.array(ed["points"])
            k = np.array(ed["keep"], bool)
            cen = P[k].mean(axis=0)
            d = np.linalg.svd(P[k] - cen)[2][0]
            lines.append((P, k, cen, d))
        for col in range(4):
            ax = axs[row, col]
            x0, y0 = q[col]
            ax.imshow(I)
            for P, k, cen, d in lines:
                tt = np.array([-3000, 3000])
                ax.plot(cen[0] + tt * d[0], cen[1] + tt * d[1], color=BLUE, lw=1.1, zorder=2)
            ax.scatter(*mk[col], marker="+", s=110, color=ORANGE, lw=1.8, zorder=4)
            ax.scatter(x0, y0, s=60, facecolor="none", edgecolor=BLUE, lw=1.8, zorder=5)
            ax.set_xlim(x0 - r, x0 + r)
            ax.set_ylim(y0 + r, y0 - r)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{c['id']} {names[col]}: moved {c['corner_refine_shift_px'][col]:.1f} px", fontsize=8.5)
    from matplotlib.lines import Line2D
    hl = [Line2D([], [], color=BLUE, lw=1.4, label="side: line fitted to the edge along the middle 76 % of it"),
          Line2D([], [], color=ORANGE, marker="+", ls="", ms=10, label="marked by eye"),
          Line2D([], [], color=BLUE, marker="o", mfc="none", ls="", ms=8, label="corner = where sides meet")]
    fig.legend(handles=hl, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig_partB_boundary.png", 100)


def fig_rectified(s):
    plt = C._plt()
    rc = s["rectified"]
    fig, axs = plt.subplots(1, 4, figsize=(12, 4.9))
    m = rc["margin_cm"]
    W, H = s["object"]["width_cm"], s["object"]["height_cm"]
    for ax, c in zip(axs, s["cameras"]):
        I = img(c["id"], "rectified")
        ax.imshow(I, extent=(-m, W + m, -m, H + m))
        ax.plot([0, W, W, 0, 0], [0, 0, H, H, 0], color=AQUA, lw=1.2, ls="--")
        if c["id"] == rc["reference"]:
            sub = "reference"
        else:
            v = rc["vs_reference"][c["id"]]
            sub = f"lines up with {rc['reference']} to {v['shift_norm_mm']:.1f} mm"
        ax.set_title(f"through camera {c['id']}\n{sub}", fontsize=9.5)
        ax.set_xticks([0, W])
        ax.set_yticks([0, H])
        ax.set_xticklabels(["0", f"{W:g} cm"])
        ax.set_yticklabels(["0", f"{H:g}"])
    fig.suptitle("The panel front-on, rebuilt from each photo with its recovered camera (dashed: 19.5 x 28.5 cm)",
                 fontsize=10.5, color=INK)
    fig.tight_layout()
    save(fig, "fig_partB_rectified.png", 110)


def fig_flatness(s, a):
    plt = C._plt()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#e9e8e3", ORANGE])
    Xw = a["Xw"][a["good"]]
    z = Xw[:, 2] * 10
    W, H = s["object"]["width_cm"], s["object"]["height_cm"]
    bnd = np.array(s["boundary"]["corners_cm"])
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axs[0]
    lim = np.percentile(np.abs(z), 98)
    sc = ax.scatter(Xw[:, 0], Xw[:, 1], c=z, cmap=cmap, vmin=-lim, vmax=lim, s=9, lw=0)
    bb = np.r_[bnd, bnd[:1]]
    ax.plot(bb[:, 0], bb[:, 1], color=INK, lw=1.4)
    ax.set_aspect("equal")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("distance from the fitted plane (mm, + towards the cameras)", color=INK2)
    ax.set_title(f"{len(z)} points: {s['plane']['rms_mm']:.1f} mm RMS from one plane", fontsize=10)
    b = axs[1]
    bu = s["plane"]["bulge"]
    b.scatter(Xw[:, 0], z, s=6, color=BLUE, alpha=0.55, lw=0, label="points")
    xs = np.linspace(0, W, 100)
    u = (xs - W / 2) / (W / 2)
    v2 = np.mean(((Xw[:, 1] - H / 2) / (H / 2)) ** 2)
    b.plot(xs, bu["c0_mm"] + bu["c_across_mm"] * u ** 2 + bu["c_up_mm"] * v2, color=ORANGE, lw=2.2,
           label="curved fit z = c0 + c1 u² + c2 v² (at the mean height)")
    b.axhline(0, color=MUTED, lw=1)
    for k, cz in enumerate(s["boundary"]["corner_z_mm"]):
        b.scatter(bnd[k, 0], cz, marker="s", color=INK, s=36, zorder=4, label="the four corners" if k == 0 else None)
    b.set_xlabel("x, across the panel (cm)")
    b.set_ylabel("distance from the plane (mm)")
    b.set_title(f"Bowed out: the middle stands {bu['centre_minus_side_edges_mm']:.1f} mm proud of the side edges",
                fontsize=10)
    style(b, "y")
    b.legend(loc="lower center", fontsize=8.5, frameon=False)
    fig.tight_layout()
    save(fig, "fig_partB_flatness.png", 120)


def chart_cameras(s):
    plt = C._plt()
    cams = s["cameras"]
    ids = [c["id"] for c in cams]
    x = np.arange(len(ids))
    w = 0.26
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axs[0]
    series = [("reconstruction vs tape", [c["error_norm_cm"] for c in cams], BLUE),
              ("own photo (PnP) vs tape", [c["pnp_error_norm_cm"] for c in cams], ORANGE),
              ("reconstruction vs PnP", [c["pnp_vs_sfm_cm"] for c in cams], AQUA)]
    for k, (lab, vals, colr) in enumerate(series):
        bars = ax.bar(x + (k - 1) * (w + 0.02), vals, w, color=colr, label=lab)
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v + 0.08, f"{v:.1f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"camera {i}" for i in ids])
    ax.set_ylabel("distance between positions (cm)")
    ax.set_title("Camera positions: how far apart the three answers are", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax)
    b = axs[1]
    comp = np.array([c["error_cm"] for c in cams])
    for k, (lab, colr) in enumerate((("x (right)", BLUE), ("y (up)", ORANGE), ("z (back)", AQUA))):
        bars = b.bar(x + (k - 1) * (w + 0.02), comp[:, k], w, color=colr, label=lab)
        for bx, v in zip(bars, comp[:, k]):
            b.text(bx.get_x() + bx.get_width() / 2, v + (0.1 if v >= 0 else -0.1), f"{v:+.1f}", ha="center",
                   va="bottom" if v >= 0 else "top", fontsize=8, color=INK2)
    b.axhline(0, color=AXIS, lw=1)
    b.set_xticks(x)
    b.set_xticklabels([f"camera {i}" for i in ids])
    b.set_ylabel("reconstruction minus tape (cm)")
    b.set_title("Where the difference is (by axis)", fontsize=10)
    b.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    lo, hi = comp.min(), comp.max()
    b.set_ylim(min(lo - 1, -3), hi + 1.5)
    style(b)
    fig.tight_layout()
    save(fig, "chart_partB_cameras.png", 120)


def all_figures():
    s, a, e = load()
    for fn, args in ((fig_photos, (s, a)), (fig_matches, (s, a)), (fig_scene, (s, a)), (fig_boundary, (s, e)),
                     (fig_rectified, (s,)), (fig_flatness, (s, a)), (chart_cameras, (s,))):
        fn(*args)
        print("  figure:", fn.__name__, flush=True)


if __name__ == "__main__":
    all_figures()
