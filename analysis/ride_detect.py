# ride_detect.py <seq> [--vib V] [--quiet Q] [--print]: GT-free moving-platform ride detector from the IMU alone.
# Per 1 s step over a centred 4 s window: "quiet" = no steps (std of |accel| < Q m/s^2, visloc-rs's batch BA uses 0.5 over 4 s);
# "vibration" = RMS of |accel| band-passed 8-40 Hz (a vehicle shakes the head more than standing). Ride = quiet AND vibration > V,
# gaps < 10 s filled, segments >= 20 s kept. Times are seconds from the walk's first cam0 frame.
import argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt

ap = argparse.ArgumentParser()
ap.add_argument("seq"); ap.add_argument("--vib", type=float, default=0.15); ap.add_argument("--quiet", type=float, default=0.5)
ap.add_argument("--print", action="store_true"); ap.add_argument("--label", type=float, nargs=2, help="ride start end (s): score")
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
a = ap.parse_args()
base = f"{a.data_root}/{a.seq}"
imu = np.loadtxt(f"{base}/imu.txt"); t0 = float(np.loadtxt(f"{base}/camstamp_cam0.txt", dtype=str)[0, 0])
t = imu[:, 0] - t0; fs = 1 / np.median(np.diff(t))
am = np.linalg.norm(imu[:, 4:7], axis=1)
hp = sosfiltfilt(butter(4, [8, min(40, fs / 2.2)], "bandpass", fs=fs, output="sos"), am)
gm = np.linalg.norm(imu[:, 1:4], axis=1)
T = np.arange(2, t[-1] - 2, 1.0)
i0, i1 = np.searchsorted(t, T - 2), np.searchsorted(t, T + 2)
q = np.array([am[i:j].std() for i, j in zip(i0, i1)]); vib = np.array([np.sqrt(np.mean(hp[i:j] ** 2)) for i, j in zip(i0, i1)])
gy = np.array([gm[i:j].mean() for i, j in zip(i0, i1)])
r = (q < a.quiet) & (vib > a.vib)


def segs(m, fill=10, keep=20):
    s, out = None, []
    for k, x in enumerate(np.r_[m, False]):
        if x and s is None:
            s = k
        elif not x and s is not None:
            out.append([T[s], T[k - 1] + 1]); s = None
    merged = []
    for s_, e_ in out:
        if merged and s_ - merged[-1][1] < fill:
            merged[-1][1] = e_
        else:
            merged.append([s_, e_])
    return [(s_, e_) for s_, e_ in merged if e_ - s_ >= keep]


S = segs(r)
if a.print:
    for k in range(len(T)):
        print(f"{T[k]:6.0f} quiet-std {q[k]:.2f} vib {vib[k]:.3f} gyro {gy[k]:.3f} {'RIDE' if r[k] else ''}")
print(f"{a.seq}: {t[-1]:.0f} s, rides (s): " + ", ".join(f"{s:.0f}-{e:.0f}" for s, e in S) + f"  [quiet < {a.quiet}, vib > {a.vib}]")
if a.label:
    L0, L1 = a.label; det = np.zeros(len(T), bool)
    for s, e in S:
        det |= (T >= s) & (T < e)
    lab = (T >= L0) & (T < L1)
    print(f"  found {np.mean(det[lab]) * 100:.0f}% of the labelled ride; false-ride time {np.sum(det & ~lab):.0f} s = {np.mean(det & ~lab) * 100:.1f}% of the walk")
