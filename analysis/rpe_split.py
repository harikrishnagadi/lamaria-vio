#!/usr/bin/env python3
"""rpe_split.py gt.tum name=traj [name=traj ...]: relative pose error over growing time gaps (diagnosis, GT walks only).
Small error at 1-10 s but large at 120-240 s = drift the BA/loops must remove; large already at 1-10 s = tracking.
Per gap: median translation error (m), as % of the GT distance over the gap, and median rotation error (deg)."""
import sys

import numpy as np
from scipy.spatial.transform import Rotation

GAPS = (1, 10, 30, 120, 240)


def load(f):
    d = np.loadtxt(f)
    t = d[:, 0] / 1e9 if d[0, 0] > 1e10 else d[:, 0]
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(d[:, 4:8]).as_matrix()
    T[:, :3, 3] = d[:, 1:4]
    return t, T


tg, G = load(sys.argv[1])
for arg in sys.argv[2:]:
    name, f = arg.split("=", 1)
    t, T = load(f)
    i = np.clip(np.searchsorted(tg, t), 1, len(tg) - 1)
    i = np.where(np.abs(tg[i - 1] - t) < np.abs(tg[i] - t), i - 1, i)
    ok = np.abs(tg[i] - t) < 0.02
    t, T, Gm = t[ok], T[ok], G[i[ok]]
    out = []
    for gap in GAPS:
        j = np.searchsorted(t, t + gap)
        a = np.nonzero(j < len(t))[0][::5]   # every 5th start keeps it fast
        b = j[a]
        E = np.linalg.inv(np.linalg.inv(Gm[a]) @ Gm[b]) @ (np.linalg.inv(T[a]) @ T[b])
        et = np.linalg.norm(E[:, :3, 3], axis=1)
        dist = np.array([np.linalg.norm(np.diff(Gm[x:y + 1, :3, 3], axis=0), axis=1).sum() for x, y in zip(a, b)])
        er = np.degrees(np.linalg.norm(Rotation.from_matrix(E[:, :3, :3]).as_rotvec(), axis=1))
        out.append(f"{gap:>3d}s {np.median(et):6.3f} m {100 * np.median(et / np.maximum(dist, 0.1)):5.1f}% {np.median(er):5.2f}deg")
    print(f"{name:8s} " + " | ".join(out))
