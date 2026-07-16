"""Densify a keyframe trajectory to all frame timestamps via SE3 interpolation.
Output: official LaMAria format (ns timestamps, 8 columns)."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

kf_file, camstamp, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.loadtxt(kf_file)
ts = d[:, 0].astype(np.float64)
if ts[0] > 1e7: ts = ts / 1e9  # ns vs s: no valid seconds ts exceeds 1e7
pos, quat = d[:, 1:4], d[:, 4:8]  # qx qy qz qw
slerp = Slerp(ts, Rotation.from_quat(quat))
frames = np.array([float(l.split()[0]) for l in open(camstamp)])
frames = frames[(frames >= ts[0]) & (frames <= ts[-1])]
pi = np.array([np.interp(frames, ts, pos[:, k]) for k in range(3)]).T
qi = slerp(frames).as_quat()
with open(out, "w") as f:
    for t, p, q in zip(frames, pi, qi):
        f.write(f"{int(round(t*1e9))} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
print(f"densified: {len(ts)} kf -> {len(frames)} frames -> {out}")
