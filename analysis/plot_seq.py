"""Error-over-time plot and top-down map for one sequence: every estimate Sim3-aligned to the pGT (as evo -as).

The map's backdrop is FoundationVIO's dense point cloud, moved into the pGT frame with FoundationVIO's own Sim3.
usage: python plot_seq.py R_01_easy [--tags v4fac fvio_da3l odo] [--cloud <run dir>/slam_clouds_downsampled]
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--tags", nargs="+", default=["v4fac", "fvio_da3l", "odo"])
ap.add_argument("--cloud", help="FoundationVIO slam_clouds_downsampled dir (pairs with the fvio tag)")
ap.add_argument("--runs", default=str(Path.home() / "paper/lamaria_runs"))
a = ap.parse_args()

# reference palette (dataviz skill, light mode): slots 1-3 validate all-pairs; GT wears primary ink
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOR = dict(zip(a.tags, ["#2a78d6", "#eb6834", "#1baf7a"]))
NAME = {"v4fac": "v4 (factory extrinsic)", "fvio_da3l": "FoundationVIO (DA3-Large)",
        "fvio_da3n_nolc": "FoundationVIO (DA3-Giant)", "odo": "Old pipeline (MASt3R odo)"}


def umeyama(src, dst):
    """s, R, t with dst ~ s R src + t."""
    ms, md = src.mean(0), dst.mean(0)
    S, D = src - ms, dst - md
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    W = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ W @ Vt
    s = (sig * np.diag(W)).sum() / (S ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def load(tag):
    p = Path(a.runs) / (f"old/{a.seq}_{tag}.tum" if tag in ("odo", "ft", "fnoise") else f"{a.seq}_{tag}.tum")
    return np.loadtxt(p, comments="#")


gt = np.loadtxt(Path(a.runs) / f"{a.seq}_gt.tum")
t0 = gt[0, 0]
res = {}
for tag in a.tags:
    e = load(tag)
    i = np.clip(np.searchsorted(gt[:, 0], e[:, 0]), 1, len(gt) - 1)
    i = np.where(np.abs(gt[i - 1, 0] - e[:, 0]) < np.abs(gt[i, 0] - e[:, 0]), i - 1, i)
    ok = np.abs(gt[i, 0] - e[:, 0]) < 0.1  # evo --t_max_diff 0.1
    sim = umeyama(e[ok, 1:4], gt[i[ok], 1:4])
    P = sim[0] * e[:, 1:4] @ sim[1].T + sim[2]
    err = np.linalg.norm(P[ok] - gt[i[ok], 1:4], axis=1)
    res[tag] = dict(t=e[ok, 0] - t0, err=err, P=P, sim=sim, rmse=np.sqrt((err ** 2).mean()))
    print(f"{a.seq} {tag}: ATE {res[tag]['rmse']:.3f} m, Sim3 scale {sim[0]:.3f}, {ok.sum()} poses")

plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 11, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
out = Path(a.runs) / "viz"
out.mkdir(exist_ok=True)

# ---- plot: position error over time ----
fig, ax = plt.subplots(figsize=(10, 4.6), facecolor=SURF)
ax.set_facecolor(SURF)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
for tag in a.tags:
    r = res[tag]
    ax.plot(r["t"], r["err"], color=COLOR[tag], lw=2, label=f"{NAME.get(tag, tag)}  ATE {r['rmse']:.2f} m")
ax.set_xlabel("time [s]")
ax.set_ylabel("position error after Sim3 alignment [m]")
ax.set_ylim(bottom=0)
ax.set_title(f"{a.seq}: position error over time", loc="left", fontsize=13, color=INK, pad=12)
ax.legend(frameon=False, loc="upper left", fontsize=10)
fig.tight_layout()
fig.savefig(out / f"{a.seq}_error.png", dpi=170, facecolor=SURF)

# ---- map: top-down, FoundationVIO cloud as backdrop ----
fig, ax = plt.subplots(figsize=(9, 9), facecolor=SURF)
ax.set_facecolor(SURF)
if a.cloud:
    import open3d as o3d  # noqa: PLC0415 - only for the backdrop

    fv = next(t for t in a.tags if t.startswith("fvio"))
    s, R, t = res[fv]["sim"]
    pts, col = [], []
    for f in sorted(Path(a.cloud).glob("*.ply")):
        c = o3d.io.read_point_cloud(str(f))
        pts.append(np.asarray(c.points)); col.append(np.asarray(c.colors).mean(1))
    pts, col = s * np.concatenate(pts) @ R.T + t, np.concatenate(col)
    zg = np.median(gt[:, 3])
    keep = (pts[:, 2] > zg - 2.5) & (pts[:, 2] < zg + 4.0)  # ground to first floor: no sky or rooftops
    rng = np.random.default_rng(0)
    idx = rng.choice(np.flatnonzero(keep), min(keep.sum(), 400_000), replace=False)
    ax.scatter(pts[idx, 0], pts[idx, 1], s=0.15, c=0.35 + 0.6 * col[idx], cmap="gray", vmin=0, vmax=1,
               linewidths=0, rasterized=True, zorder=1)
ax.plot(gt[:, 1], gt[:, 2], color=INK, lw=2.4, label="Ground truth (pGT)", zorder=3)
for tag in a.tags:
    P = res[tag]["P"]
    ax.plot(P[:, 0], P[:, 1], color=COLOR[tag], lw=1.6, label=f"{NAME.get(tag, tag)}  {res[tag]['rmse']:.2f} m",
            zorder=4)
ax.scatter(*gt[0, 1:3], s=70, color=SURF, edgecolors=INK, linewidths=2, zorder=5)
ax.annotate("start", gt[0, 1:3], xytext=(10, -16), textcoords="offset points", color=INK, fontsize=10,
            bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec="none"), zorder=6)
ax.set_aspect("equal")
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title(f"{a.seq}: trajectories over the FoundationVIO map (top-down, pGT frame)", loc="left",
             fontsize=13, color=INK, pad=12)
lo, hi = gt[:, 1:3].min(0) - 8, gt[:, 1:3].max(0) + 8
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
ax.legend(frameon=True, facecolor=SURF, edgecolor=GRID, loc="best", fontsize=10)
fig.tight_layout()
fig.savefig(out / f"{a.seq}_map.png", dpi=170, facecolor=SURF)
print(f"wrote {out}/{a.seq}_error.png and {a.seq}_map.png")
