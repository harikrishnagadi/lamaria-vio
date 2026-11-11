# ride_imu.py <seq> <basalt.tum> <calib.npy> <t0 t1> [--ref_h H --ref_up U]: IMU dead reckoning across a detected ride segment
# (ride_detect.py; seconds from the first cam0 frame), GT-free. Orientation from Basalt (slerp), the rectified IMU (imu_rect.txt,
# shifted by the camera-IMU offset cal[0] ms as window_ba.py), world z up. Velocity starts at Basalt's (2 s mean) at t0.
# Variants: raw; "cal" = the first --still s of the segment (standing at the stop) measure the world-frame accel offset
# (accel bias + tilt error together) and it is removed; "cal+zupt" = also forcing the velocity back to Basalt's at t1 (the
# alighting stop), the error ramped linearly. Prints each variant's 3D / horizontal / up chord over the segment, Basalt's,
# and the change from tilting Basalt's orientation by +-0.1 / +-0.3 deg (about the x and y world axes).
import argparse
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

ap = argparse.ArgumentParser()
ap.add_argument("seq"); ap.add_argument("tum"); ap.add_argument("calib"); ap.add_argument("t0", type=float); ap.add_argument("t1", type=float)
ap.add_argument("--still", type=float, default=10.0); ap.add_argument("--ref_h", type=float); ap.add_argument("--ref_up", type=float)
ap.add_argument("--outer", type=float, nargs=2, help="chord from this time to that one (CP sightings): Basalt outside the segment, IMU inside")
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
a = ap.parse_args()
base = f"{a.data_root}/{a.seq}"
tc0 = float(np.loadtxt(f"{base}/camstamp_cam0.txt", dtype=str)[0, 0])
imu = np.loadtxt(f"{base}/imu_rect.txt"); ti = imu[:, 0] - np.load(a.calib)[0] * 1e-3 - tc0
b = np.loadtxt(a.tum); tb = b[:, 0] - tc0
m = (ti >= a.t0) & (ti <= a.t1) & (ti > tb[0]) & (ti < tb[-1]); t, acc = ti[m], imu[m, 4:7]
Rb = Slerp(tb, R.from_quat(b[:, 4:8]))(t)
pb = np.c_[[np.interp(x, tb, b[:, i]) for x in (a.t0, a.t1) for i in (1, 2, 3)]].reshape(2, 3)
po = np.c_[[np.interp(x, tb, b[:, i]) for x in a.outer for i in (1, 2, 3)]].reshape(2, 3) if a.outer else None
outside = (pb[0] - po[0]) + (po[1] - pb[1]) if a.outer else 0   # Basalt's part of the chord before and after the segment


def vel_b(x):   # Basalt's velocity, 2 s mean around x
    k = (tb >= x - 1) & (tb <= x + 1)
    return (b[k][-1, 1:4] - b[k][0, 1:4]) / max(tb[k][-1] - tb[k][0], 1e-3)


G = np.array([0, 0, 9.81])


def run(Rw, cal, zupt):
    aw = Rw.apply(acc) - G
    if cal:
        aw -= aw[t < a.t0 + a.still].mean(0)
    dt = np.diff(t, prepend=t[0])
    v = vel_b(a.t0) + np.cumsum(aw * dt[:, None], axis=0)
    if zupt:
        v -= np.outer((t - t[0]) / (t[-1] - t[0]), v[-1] - vel_b(a.t1))
    p = np.cumsum(v * dt[:, None], axis=0)
    return p[-1] - p[0] + outside, np.linalg.norm(v[:, :2], axis=1).max()


def fmt(d):
    return f"3D {np.linalg.norm(d):6.1f} m  horiz {np.linalg.norm(d[:2]):6.1f}  up {d[2]:+6.1f}"


ref = np.hypot(a.ref_h, a.ref_up) if a.ref_h else None
print(f"{a.seq} segment {a.t0:.0f}-{a.t1:.0f} s ({t[-1] - t[0]:.0f} s of IMU)" + (f"; reference 3D chord {ref:.1f} m (horiz {a.ref_h}, up {a.ref_up})" if ref else ""))
d = pb[1] - pb[0] + outside; print(f"  Basalt              {fmt(d)}" + (f"  ({(np.linalg.norm(d) / ref - 1) * 100:+.0f}%)" if ref else ""))
for name, cal, z in (("raw", False, False), ("raw+zupt", False, True), ("cal", True, False), ("cal+zupt", True, True)):
    d, vmax = run(Rb, cal, z)
    line = f"  IMU {name:15s} {fmt(d)}  max horiz speed {vmax:4.1f} m/s" + (f"  ({(np.linalg.norm(d) / ref - 1) * 100:+.0f}%)" if ref else "")
    sens = []
    for deg in (0.1, 0.3):
        for ax in ((1, 0, 0), (0, 1, 0)):
            for s in (1, -1):
                dd, _ = run(R.from_rotvec(np.radians(s * deg) * np.array(ax)) * Rb, cal, z)
                sens.append((deg, abs(np.linalg.norm(dd) - np.linalg.norm(d))))
    print(line + "  | tilt sens: " + ", ".join(f"{deg} deg max {max(x for g_, x in sens if g_ == deg):.1f} m" for deg in (0.1, 0.3)))
