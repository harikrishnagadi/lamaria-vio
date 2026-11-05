"""Another VIO's trajectory (TUM, seconds, world_from_imu) as a v4-style run for window_ba.py / revisit.py: the
per-frame output <out> (ns), <out>.odo (the same, no loop closure), and <out>.loopdb.pkl with a keyframe every 10
frames of v4's image list (it skips the first 10), no loops. Poses between VIO samples are interpolated.
usage: python vio_to_db.py basalt.tum R_04_medium --out run.txt
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ap = argparse.ArgumentParser()
ap.add_argument("tum")
ap.add_argument("seq")
ap.add_argument("--out", required=True)
ap.add_argument("--kf_every", type=float, default=10, help="a keyframe every this many frames (10: 2 Hz on Aria's 20 Hz; 2.5: 8 Hz, strides 3/2)")
ap.add_argument("--data_root", default=str(Path.home() / "paper/lamaria_data/training"))
a = ap.parse_args()
v = np.loadtxt(a.tum)
v = v[np.r_[True, np.diff(v[:, 0]) > 0]]
ts = np.loadtxt(f"{a.data_root}/{a.seq}/camstamp_cam0.txt", dtype=str)[10:, 0].astype(float)
inside = (ts >= v[0, 0]) & (ts <= v[-1, 0])
R = Slerp(v[:, 0], Rotation.from_quat(v[:, 4:8]))(ts[inside])
P = np.column_stack([np.interp(ts[inside], v[:, 0], v[:, c]) for c in (1, 2, 3)])
idx = np.nonzero(inside)[0]
with open(a.out, "w") as fo:
    for t, p, q in zip(ts[inside], P, R.as_quat()):
        fo.write(f"{int(round(t * 1e9))} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
Path(a.out + ".odo").write_text(Path(a.out).read_text())
kfs = []
for j, i in enumerate(idx):
    if i // a.kf_every != (i - 1) // a.kf_every:   # = i % k == 0 for integer k
        T = np.eye(4); T[:3, :3] = R[j].as_matrix(); T[:3, 3] = P[j]
        kfs.append(dict(i=int(i), t=float(ts[i]), T=T, v={}))
pickle.dump(dict(kfs=kfs, Ks=None, T_bcs=None, loops=[], stats={}), open(a.out + ".loopdb.pkl", "wb"))
print(f"{a.seq}: {inside.sum()} of {len(ts)} frames covered, {len(kfs)} keyframes")
