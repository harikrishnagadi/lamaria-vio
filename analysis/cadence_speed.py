# cadence_speed.py: E4 (GT diagnosis only, training walks). Per 30 s block: step cadence from the accelerometer (dominant
# 1.2-2.6 Hz frequency of |a|), GT horizontal speed, and our final's local scale error (oracle knots, ~/paper/lamaria_runs/e3).
# Speed model cadence x step length L: L fitted on R_01-R_07 only (global), and per walk (upper bound: L known per walk).
import numpy as np
from scipy.signal import welch

W = ["R_01_easy", "R_02_easy", "R_03_easy", "R_04_medium", "R_05_medium", "R_06_medium", "R_07_medium", "R_08_hard", "R_09_hard", "R_10_hard"]
rows = []
for w in W:
    imu = np.loadtxt(f"/Users/hari/paper/lamaria_data/training/{w}/imu.txt")
    gt = np.loadtxt(f"/Users/hari/paper/lamaria_runs/{w}_gt.tum")
    kn = np.load(f"/Users/hari/paper/lamaria_runs/e3/{w}_knots.npz")
    ti = imu[:, 0]; fs = 1 / np.median(np.diff(ti))
    am = np.linalg.norm(imu[:, 4:7], axis=1)
    for b0 in np.arange(gt[0, 0], gt[-1, 0] - 30, 30):
        m = (ti >= b0) & (ti < b0 + 30); g = gt[(gt[:, 0] >= b0) & (gt[:, 0] < b0 + 30)]
        if m.sum() < fs * 25 or len(g) < 100:
            continue
        v = np.sum(np.linalg.norm(np.diff(g[:, 1:3], axis=0), axis=1)) / 30   # horizontal (GT z up)
        if v < 0.4:   # standing or turning in place: no gait
            continue
        f, P = welch(am[m] - am[m].mean(), fs=fs, nperseg=int(fs * 8))
        band = (f > 1.2) & (f < 2.6); cad = f[band][np.argmax(P[band])]
        k = (kn["knots"] >= b0) & (kn["knots"] < b0 + 30)
        sc = kn["scale"][k].mean() - 1 if k.any() else np.nan
        rows.append((W.index(w), v, cad, sc))
r = np.array(rows); wi, v, cad, sc = r.T
tr = wi <= 6
L = np.sum(v[tr] * cad[tr]) / np.sum(cad[tr] ** 2)   # least squares, through 0
e_g = cad * L / v - 1
e_w = np.zeros_like(v)
for i in np.unique(wi):
    m = wi == i; Li = np.sum(v[m] * cad[m]) / np.sum(cad[m] ** 2); e_w[m] = cad[m] * Li / v[m] - 1
ok = np.isfinite(sc)
print(f"{len(r)} walking blocks of 30 s; global step length {L:.3f} m/step (fit R_01-R_07)")
print(f"speed error std, global L: R_01-07 {e_g[tr].std() * 100:.1f}%, R_08-10 {e_g[~tr].std() * 100:.1f}% (mean {e_g[~tr].mean() * 100:+.1f}%)")
print(f"speed error std, per-walk L (upper bound): {e_w.std() * 100:.1f}%")
print(f"our final's 30 s scale error std (same blocks): {sc[ok].std() * 100:.2f}%")
print(f"correlation per-walk-L cadence error vs our scale error: {np.corrcoef(e_w[ok], sc[ok])[0, 1]:+.2f} (n {ok.sum()})")
print(f"cadence range {cad.min():.2f}-{cad.max():.2f} Hz, speed {v.min():.2f}-{v.max():.2f} m/s")
