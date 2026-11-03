#!/usr/bin/env python3
"""gyro_bias_check.py gt.tum imu.txt calib.npy est.txt est.states.npz [window_ba.log] [chord s] [bias_out]: is the heading drift of a run its
gyro bias error? (diagnosis, GT walks whose GT is in our IMU frame, R_01-R_10.) On chords of --chord s:
  GT-implied gyro bias: the constant body-frame bias that makes the integrated gyro match GT's relative rotation;
  heading error (world z, deg) of the run's output, of the gyro integrated with the run's own bias, and with zero bias.
If the output's heading error follows the gyro-with-own-bias one, the windows' bias error is what drifts the heading."""
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

CH = float(sys.argv[7]) if len(sys.argv) > 7 else 30.0
g = np.loadtxt(sys.argv[1]); g = g[np.r_[True, np.diff(g[:, 0]) > 0]]
imu = np.loadtxt(sys.argv[2]); ti = imu[:, 0] - np.load(sys.argv[3])[0] * 1e-3; w = imu[:, 1:4]
E = np.loadtxt(sys.argv[4]); te = E[:, 0] / 1e9
st = np.load(sys.argv[5]); kt, kb = st["t"], st["b"][:, 3:]   # final per-keyframe gyro bias

dt = np.diff(ti, append=ti[-1])
Rc = np.empty((len(ti), 3, 3)); Rc[0] = np.eye(3)   # gyro integrated with zero bias, body at t0 -> body at ti
step = R.from_rotvec(w * dt[:, None]).as_matrix()
for i in range(1, len(ti)):
    Rc[i] = Rc[i - 1] @ step[i - 1]
bi = np.stack([np.interp(ti, kt, kb[:, j]) for j in range(3)], 1)   # run's bias at each IMU sample
Rb = np.empty_like(Rc); Rb[0] = np.eye(3)   # gyro integrated with the run's bias
stepb = R.from_rotvec((w - bi) * dt[:, None]).as_matrix()
for i in range(1, len(ti)):
    Rb[i] = Rb[i - 1] @ stepb[i - 1]

gR = R.from_quat(g[:, 4:8])
eR = R.from_quat(E[:, 4:8])

def rot_at(ts, Rs, t):
    i = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)); i -= (t - ts[i - 1]) < (ts[i] - t)
    return Rs[i]


rows = []
def gt_bias(t0, t1):   # GT-implied body-frame gyro bias over [t0, t1]
    G0, G1 = rot_at(g[:, 0], gR, t0), rot_at(g[:, 0], gR, t1)
    i0, i1 = np.searchsorted(ti, [t0, t1])
    A = np.einsum("i,ikl->kl", dt[i0:i1], Rc[i0].T @ Rc[i0:i1])   # sum dt * dR(t0, t): dI dG^T = Exp(A b) to first order
    return np.linalg.solve(A, R.from_matrix(Rc[i0].T @ Rc[i1] @ (G0.inv() * G1).as_matrix().T).as_rotvec())


if len(sys.argv) > 8:   # --bg_oracle input for window_ba: 10 s chords every 2 s
    tb = np.arange(max(g[0, 0], ti[0]) + 0.1, min(g[-1, 0], ti[-1]) - 10, 2.0)
    np.savetxt(sys.argv[8], np.c_[tb + 5, [gt_bias(t, t + 10) for t in tb]], fmt="%.6f")
t0s = np.arange(max(g[0, 0], te[0], kt[0]) + 5, min(g[-1, 0], te[-1], kt[-1]) - CH, CH)
for t0 in t0s:
    t1 = t0 + CH
    G0, G1 = rot_at(g[:, 0], gR, t0), rot_at(g[:, 0], gR, t1)
    dG = (G0.inv() * G1).as_matrix()
    i0, i1 = np.searchsorted(ti, [t0, t1])
    dI = Rc[i0].T @ Rc[i1]; dB = Rb[i0].T @ Rb[i1]
    b_gt = gt_bias(t0, t1)
    hz = lambda dX: np.degrees((G0 * R.from_matrix(dX @ dG.T) * G0.inv()).as_rotvec()[2])   # chord error about world z
    E0, E1 = rot_at(te, eR, t0), rot_at(te, eR, t1)
    h_out = hz((E0.inv() * E1).as_matrix())
    b_run = np.array([np.interp(t0 + CH / 2, kt, kb[:, j]) for j in range(3)])
    yaw_axis = G0.inv().apply([0, 0, 1])   # world up in the body at t0
    rows.append((t0 - g[0, 0], h_out, hz(dB), hz(dI), *(b_gt * 1e4), *(b_run * 1e4), (b_run - b_gt) @ yaw_axis * 1e4))
r = np.array(rows)
print(f"{len(r)} chords of {CH:.0f} s. heading error about world z, deg per chord (median |.| / rms):")
for name, c in (("output", 1), ("gyro + run bias", 2), ("gyro, zero bias", 3)):
    print(f"  {name:16s} {np.median(np.abs(r[:, c])):.3f} / {np.sqrt(np.mean(r[:, c] ** 2)):.3f}")
cc = np.corrcoef(r[:, 1], r[:, 2])[0, 1]
print(f"  corr(output, gyro + run bias) {cc:+.2f}; output - gyro+run bias rms {np.sqrt(np.mean((r[:, 1] - r[:, 2]) ** 2)):.3f}")
db = r[:, 7:10] - r[:, 4:7]
print(f"bias error (run - GT-implied) e-4 rad/s: median |.| per axis {np.median(np.abs(db), 0).round(2)}, "
      f"about world up median |.| {np.median(np.abs(r[:, 10])):.2f} (rms {np.sqrt(np.mean(r[:, 10] ** 2)):.2f}); "
      f"GT-implied bias spread (std) {r[:, 4:7].std(0).round(2)}")
print("   t   out   gyro+b  gyro0 | GT bias e-4        | run bias e-4       | err up")
for x in r:
    print(f"{x[0]:5.0f} {x[1]:+.3f} {x[2]:+.3f} {x[3]:+.3f} | {x[4]:+6.1f} {x[5]:+6.1f} {x[6]:+6.1f} | {x[7]:+6.1f} {x[8]:+6.1f} {x[9]:+6.1f} | {x[10]:+5.2f}")
