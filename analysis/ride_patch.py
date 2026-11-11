# ride_patch.py <seq> <basalt.tum> <out.tum> --calib <calib.npy>: moving-platform pre-step (D), GT-free. Finds no-step
# segments in the IMU (std of |accel| < 0.4 over 4 s, gaps < 10 s filled, >= 20 s, as ride_detect.py), keeps those that start
# and end with >= 5 s of near-zero Basalt speed, and integrates the rectified IMU across each with Basalt's orientation:
# world accel offset from the segment's first 10 s, velocity forced back to Basalt's at the end (cal+ZUPT, ride_imu.py).
# A segment SWITCHES when Basalt's chord < 0.6 x the IMU's and the IMU's >= 20 m: inside it, positions follow the IMU path from
# Basalt's start; after it, every position shifts by the end jump, so the trajectory stays continuous. Orientations stay Basalt's.
# Nothing switched: the output is a byte copy of the input.
import argparse, shutil
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

ap = argparse.ArgumentParser()
ap.add_argument("seq"); ap.add_argument("tum"); ap.add_argument("out"); ap.add_argument("--calib", required=True)
ap.add_argument("--format", choices=("tum", "final"), default="tum", help="final: the submission .txt (ns, xyz, quaternion); our BA keeps Basalt's ride, so D can patch it directly")
ap.add_argument("--no_guard", action="store_true", help="no standing guard and no standing calibration (raw + two-end ZUPT): "
                "the end-velocity ramp removes a constant accel offset exactly; on 5_11/5_12 it equals cal+ZUPT (debate.md)")
ap.add_argument("--force", action="store_true", help="diagnosis: switch every segment that passes the standing guard")
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
a = ap.parse_args()
base = f"{a.data_root}/{a.seq}"
imu = np.loadtxt(f"{base}/imu_rect.txt"); ti = imu[:, 0] - np.load(a.calib)[0] * 1e-3   # as window_ba.py
b = np.loadtxt(a.tum); tb = b[:, 0] * (1e-9 if a.format == "final" else 1)
am = np.linalg.norm(imu[:, 4:7], axis=1)

# steps-only segments (1 s steps, centred 4 s window)
T = np.arange(ti[0] + 2, ti[-1] - 2, 1.0)
i0, i1 = np.searchsorted(ti, T - 2), np.searchsorted(ti, T + 2)
quiet = np.array([am[i:j].std() < 0.4 for i, j in zip(i0, i1)])
segs, s = [], None
for k, x in enumerate(np.r_[quiet, False]):
    if x and s is None:
        s = k
    elif not x and s is not None:
        segs.append([T[s], T[k - 1] + 1]); s = None
merged = []
for s0, s1 in segs:
    if merged and s0 - merged[-1][1] < 10:
        merged[-1][1] = s1
    else:
        merged.append([s0, s1])
segs = [(s0, s1) for s0, s1 in merged if s1 - s0 >= 20 and s0 > tb[0] and s1 < tb[-1]]


def pos(x):
    return np.array([np.interp(x, tb, b[:, i]) for i in (1, 2, 3)])


def speed(x0, x1):   # Basalt's mean speed over [x0, x1]
    return np.linalg.norm(pos(x1) - pos(x0)) / (x1 - x0)


G = np.array([0, 0, 9.81]); rot = Slerp(tb, R.from_quat(b[:, 4:8]))
out = b.copy(); n_sw = 0
for s0, s1 in segs:
    if not a.no_guard and (speed(s0, s0 + 5) > 0.3 or speed(s1 - 5, s1) > 0.3):   # must start and end standing (>= 5 s near zero speed)
        print(f"{a.seq} {s0 - tb[0]:.0f}-{s1 - tb[0]:.0f} s: not standing at both ends, keep Basalt"); continue
    m = (ti >= s0) & (ti <= s1); t = ti[m]
    aw = rot(t).apply(imu[m, 4:7]) - G
    if not a.no_guard:
        aw -= aw[t < s0 + 10].mean(0)
    dt = np.diff(t, prepend=t[0])
    v = (pos(s0 + 1) - pos(s0 - 1)) / 2 + np.cumsum(aw * dt[:, None], axis=0)
    v -= np.outer((t - t[0]) / (t[-1] - t[0]), v[-1] - (pos(s1 + 1) - pos(s1 - 1)) / 2)
    p = np.cumsum(v * dt[:, None], axis=0); p -= p[0]
    ci, cb = np.linalg.norm(p[-1]), np.linalg.norm(pos(s1) - pos(s0))
    sw = a.force or (cb < 0.6 * ci and ci >= 20)
    print(f"{a.seq} {s0 - tb[0]:.0f}-{s1 - tb[0]:.0f} s: Basalt {cb:.1f} m, IMU {ci:.1f} m -> {'SWITCH' if sw else 'keep Basalt'}")
    if not sw:
        continue
    n_sw += 1
    k = (tb >= s0) & (tb <= s1)
    new = pos(s0) + np.c_[[np.interp(tb[k], t, p[:, i]) for i in range(3)]].T
    jump = (pos(s0) + p[-1]) - pos(s1)
    out[k, 1:4] = new
    out[tb > s1, 1:4] += jump
if n_sw:
    np.savetxt(a.out, out, fmt="%d %.6f %.6f %.6f %.9f %.9f %.9f %.9f" if a.format == "final" else "%.9f")
else:
    shutil.copyfile(a.tum, a.out)
print(f"{a.seq}: {len(segs)} no-step segments, {n_sw} switched -> {a.out}")
