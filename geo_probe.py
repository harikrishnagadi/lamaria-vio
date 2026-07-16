"""Feasibility probe, step 1: georeference a maslam trajectory into LV95 and
verify swissSURFACE3D LiDAR coverage + proximity. CPU-only.

Chain: maslam frame --Sim3d(from official CP eval)--> topocentric --+offset--> LV95.
"""
import json
import sys
import zipfile

import laspy
import numpy as np
from scipy.spatial import cKDTree

SEQ = "sequence_1_19"
BASE = f"/home/hari/lamaria/data/training/{SEQ}"
EVAL_NPY = "/home/hari/lamaria/phase1/eval_s119_dense/sparse_eval_result.npy"
KF_TRAJ = "/home/hari/lamaria/phase1/s119_maslam.txt"
TILE_DIR = "/home/hari/lamaria/swisstopo"

# 1) Sim3d from the official evaluation
d = np.load(EVAL_NPY, allow_pickle=True).item()
al = d["alignment"]
s = al.scale
M = np.asarray(al.matrix())  # 3x4: [sR | t]
R = M[:, :3] / s
t = M[:, 3]
print(f"Sim3d: scale={s:.4f}")

# 2) topo->LV95 offset by name-matching CPs
cp = json.load(open(f"{BASE}/sparse_gt.json"))["control_points"]
topo = d["cp_summary"]
offs = []
for _, info in topo.items():
    name = info["name"]
    if name in cp:
        meas = np.array(cp[name]["measurement"][:2], dtype=np.float64)
        tp = np.array(info["topo"][:2], dtype=np.float64)
        offs.append(meas - tp)
offs = np.array(offs)
off_xy = offs.mean(0)
print(f"topo->LV95 offset: E={off_xy[0]:.2f} N={off_xy[1]:.2f} (spread {offs.std(0)})")

# 3) trajectory -> LV95
kf = np.loadtxt(KF_TRAJ)
pos = kf[:, 1:4]
pos_topo = (s * (R @ pos.T)).T + t
E = pos_topo[:, 0] + off_xy[0]
N = pos_topo[:, 1] + off_xy[1]
print(f"trajectory LV95 bounds: E [{E.min():.0f}, {E.max():.0f}]  N [{N.min():.0f}, {N.max():.0f}]")
tiles_needed = sorted({(int(e // 1000), int(n // 1000)) for e, n in zip(E, N)})
print("tiles needed:", tiles_needed)

# 4) load covering tiles we have, proximity stats
pts = []
for te, tn in tiles_needed:
    z = f"{TILE_DIR}/swisssurface3d_2018_{te}-{tn}_2056_5728.las.zip"
    try:
        with zipfile.ZipFile(z) as zf:
            nm = [n for n in zf.namelist() if n.endswith(".las")][0]
            with zf.open(nm) as fh:
                las = laspy.read(fh)
        # keep every 20th point for speed; crop to trajectory bbox +40m
        P = np.vstack([las.x, las.y, las.z]).T[::20]
        m = (
            (P[:, 0] > E.min() - 40) & (P[:, 0] < E.max() + 40)
            & (P[:, 1] > N.min() - 40) & (P[:, 1] < N.max() + 40)
        )
        pts.append(P[m])
        print(f"tile {te}-{tn}: {m.sum():,} pts in corridor (of {len(P):,} sampled)")
    except FileNotFoundError:
        print(f"tile {te}-{tn}: MISSING")
if not pts:
    sys.exit("no tiles loaded")
P = np.vstack(pts)
tree = cKDTree(P[:, :2])
dist2d, _ = tree.query(np.c_[E, N], k=1)
print(f"2D distance traj->nearest LiDAR point: median {np.median(dist2d):.2f}m  "
      f"p90 {np.percentile(dist2d, 90):.2f}m  max {dist2d.max():.2f}m")
print("GEO_PROBE_OK" if np.median(dist2d) < 3.0 else "GEO_PROBE_SUSPECT")
