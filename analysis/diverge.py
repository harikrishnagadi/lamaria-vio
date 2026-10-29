"""Where does a VIO run break? Relative pose error over a sliding window, next to GT-free IMU motion stats.

usage: python diverge.py <seq> <tag> [--win 5]
"""
import argparse

import numpy as np
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("seq"); ap.add_argument("tag")
ap.add_argument("--win", type=float, default=5.0, help="RPE window, s")
ap.add_argument("--runs", default="/Users/hari/paper/lamaria_runs")
ap.add_argument("--data", default="/Users/hari/paper/lamaria_data/training")
a = ap.parse_args()


def load(p):
    d = np.loadtxt(p)
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(d[:, 4:8]).as_matrix()
    T[:, :3, 3] = d[:, 1:4]
    return d[:, 0], T


te, Te = load(f"{a.runs}/{a.seq}_{a.tag}.tum")
tg, Tg = load(f"{a.runs}/{a.seq}_gt.tum")
k = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1)
k -= (te - tg[k - 1]) < (tg[k] - te)
ok = np.abs(tg[k] - te) < 0.02
te, Te, Tg = te[ok], Te[ok], Tg[k[ok]]

imu = np.loadtxt(f"{a.data}/{a.seq}/imu.txt")
it, gyr, acc = imu[:, 0], imu[:, 1:4], imu[:, 4:7]

print(f"{a.seq} {a.tag}: {len(te)} matched poses, {te[-1]-te[0]:.0f} s")
print("   t[s]  rpe_t[m]  rpe_r[deg]  gt_speed[m/s] | gyro_rms[deg/s] gyro_max  acc_std[m/s2]")
j = np.searchsorted(te, te + a.win)
rows = []
for i in np.unique(np.searchsorted(te, np.arange(te[0], te[-1], a.win))):  # time-strided: R_11-13 GT is 5 Hz
    if j[i] >= len(te):
        break
    E = np.linalg.inv(np.linalg.inv(Tg[i]) @ Tg[j[i]]) @ (np.linalg.inv(Te[i]) @ Te[j[i]])
    et = np.linalg.norm(E[:3, 3])
    er = np.degrees(np.linalg.norm(Rotation.from_matrix(E[:3, :3]).as_rotvec()))
    sp = np.linalg.norm(Tg[j[i]][:3, 3] - Tg[i][:3, 3]) / a.win
    m = (it >= te[i]) & (it < te[j[i]])
    g = np.degrees(np.linalg.norm(gyr[m], axis=1))
    rows.append((te[i] - te[0], et, er, sp, np.sqrt((g ** 2).mean()), g.max(), np.linalg.norm(acc[m].std(0))))
rows = np.array(rows)
for r in rows:
    flag = " <<" if r[1] > 1.0 else ""
    print(f"{r[0]:7.0f} {r[1]:9.2f} {r[2]:10.2f} {r[3]:10.2f}    | {r[4]:10.1f} {r[5]:9.0f} {r[6]:10.2f}{flag}")
np.save(f"{a.runs}/{a.seq}_{a.tag}_rpe{a.win:g}.npy", rows)
bad = rows[:, 1] > 1.0
print(f"windows with rpe_t > 1 m: {bad.sum()}/{len(rows)}; first at t={rows[bad][0,0] if bad.any() else float('nan'):.0f} s")
