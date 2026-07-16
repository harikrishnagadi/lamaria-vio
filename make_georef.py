"""Build a georef json for a sequence from its odometry CP evaluation.
Auto-downloads missing swissSURFACE3D tiles."""
import json
import os
import subprocess
import sys

import numpy as np

seq = sys.argv[1]
eval_dir = sys.argv[2]
out = sys.argv[3]
BASE = f"/home/hari/lamaria/data/training/{seq}"
TILES = "/home/hari/lamaria/swisstopo"

ev = np.load(f"{eval_dir}/sparse_eval_result.npy", allow_pickle=True).item()
al = ev["alignment"]
s = float(al.scale)
M = np.asarray(al.matrix())
R = M[:, :3] / s
t = M[:, 3]
yaw = float(np.arctan2(R[1, 0], R[0, 0]))
cp = json.load(open(f"{BASE}/sparse_gt.json"))["control_points"]
offs = []
for _, info in ev["cp_summary"].items():
    if info["name"] in cp:
        offs.append(np.array(cp[info["name"]]["measurement"][:2]) - np.array(info["topo"][:2]))
off = np.mean(offs, axis=0)
kf = np.loadtxt(sys.argv[4])  # odometry keyframe trajectory (any ts unit, cols 1:4 = pos)
Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
pm = (s * (Rz @ kf[:, 1:4].T)).T + t + np.r_[off, 0.0]
lo, hi = pm.min(0), pm.max(0)
tiles = sorted({(int(e // 1000), int(n // 1000)) for e, n in zip(pm[:, 0], pm[:, 1])})
for te, tn in tiles:
    f = f"{TILES}/swisssurface3d_2018_{te}-{tn}_2056_5728.las.zip"
    if not os.path.exists(f):
        url = (f"https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/"
               f"swisssurface3d_2018_{te}-{tn}/swisssurface3d_2018_{te}-{tn}_2056_5728.las.zip")
        print(f"downloading tile {te}-{tn} ...", flush=True)
        subprocess.run(["wget", "-q", "-O", f, url], check=True)
json.dump({"scale": s, "yaw": yaw, "t": [float(x) for x in t], "off_xy": [float(x) for x in off],
           "bbox_lo": [float(x) for x in lo], "bbox_hi": [float(x) for x in hi],
           "tiles": [[int(a), int(b)] for a, b in tiles]}, open(out, "w"), indent=1)
print(f"georef written: {out}; tiles: {tiles}", flush=True)
