# rig_axes.py <seq> <calib.npy> [--stride N] [--block S]: GT-free check of how the cam0-cam1 rotation drifts on all 3 axes.
# Per frame (every --stride-th): SIFT cam0 vs cam1, ratio 0.8, pairs within 8 px (Sampson) of the factory epipolar line.
# Per --block s of walk: the rotation of cam1 (axes: toe-in = window_ba's TOE_AX, baseline, third) that minimises the robust
# Sampson error. Epipolar geometry sees rotations off the baseline normal well and the toe-in only weakly: its std is printed.
import argparse, sys
import cv2, numpy as np, yaml
from scipy.optimize import least_squares

ap = argparse.ArgumentParser()
ap.add_argument("seq"); ap.add_argument("calib")
ap.add_argument("--stride", type=int, default=10); ap.add_argument("--block", type=float, default=60)
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
a = ap.parse_args()
base = f"{a.data_root}/{a.seq}"; cal = np.load(a.calib)
Ks, Tbc = {}, {}
for c in (0, 1):   # as window_ba.py
    y = yaml.safe_load(open(f"{base}/calib_cam{c}.yaml"))
    fx, fy, cx, cy = y["calibration"][:4]
    Ks[c] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    T = np.array(y["Tic"], float); Rd = cv2.Rodrigues(np.deg2rad(cal[1 + 3 * c: 4 + 3 * c]))[0]
    Tbc[c] = np.block([[Rd @ T[:3, :3], (Rd @ T[:3, 3])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
inv = np.linalg.inv
T01 = inv(Tbc[0]) @ Tbc[1]
toe = np.cross([0, 0, 1.0], inv(T01)[:3, 3]); toe /= np.linalg.norm(toe)   # window_ba's TOE_AX (cam1 frame)
bl = inv(T01)[:3, 3] / np.linalg.norm(inv(T01)[:3, 3]); third = np.cross(toe, bl)
AX = np.array([toe, bl, third])   # rows: unit axes in cam1's frame


def E_of(dr):   # cam1 turned by rotation vector dr (cam1 frame), as window_ba's toe_T: T01 @ R(dr)
    T = T01 @ np.block([[cv2.Rodrigues(dr)[0], np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
    return np.cross(np.eye(3), T[:3, 3]) @ T[:3, :3]


def sampson(E, x0, x1):   # px (cam0 focal)
    l0, l1 = x1 @ E.T, x0 @ E
    return np.einsum("ij,ij->i", x0, l0) / np.sqrt(l0[:, 0] ** 2 + l0[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2) * Ks[0][0, 0]


names = {c: np.loadtxt(f"{base}/camstamp_cam{c}.txt", dtype=str) for c in (0, 1)}
sift, bf = cv2.SIFT_create(1500, contrastThreshold=0.01), cv2.BFMatcher(cv2.NORM_L2)
E0, rows = E_of(np.zeros(3)), []
for i in range(0, min(len(names[0]), len(names[1])), a.stride):
    im = [cv2.imread(f"{base}/{a.seq}/aria/cam{c}/data/{names[c][i, 1]}", cv2.IMREAD_GRAYSCALE) for c in (0, 1)]
    if any(m is None for m in im):
        continue
    (k0, d0), (k1, d1) = (sift.detectAndCompute(m, None) for m in im)
    if d0 is None or d1 is None or len(d0) < 20 or len(d1) < 20:
        continue
    good = [m for m, m2 in (p for p in bf.knnMatch(d0, d1, k=2) if len(p) == 2) if m.distance < 0.8 * m2.distance]
    if not good:
        continue
    x0 = np.c_[[k0[m.queryIdx].pt for m in good], np.ones(len(good))] @ inv(Ks[0]).T
    x1 = np.c_[[k1[m.trainIdx].pt for m in good], np.ones(len(good))] @ inv(Ks[1]).T
    ok = np.abs(sampson(E0, x0, x1)) < 8
    rows += [(float(names[0][i, 0]), *p, *q) for p, q in zip(x0[ok], x1[ok])]
d = np.array(rows)
if not len(d):
    sys.exit(f"{a.seq}: no stereo pairs")
t = d[:, 0] - d[0, 0]


def fit(m):
    x0, x1 = d[m, 1:4], d[m, 4:7]
    r = least_squares(lambda p: sampson(E_of(AX.T @ np.radians(p)), x0, x1), np.zeros(3), loss="soft_l1", f_scale=1.0)
    J = r.jac; s2 = np.median(np.abs(r.fun)) ** 2 * 2.2   # robust residual scale
    sd = np.sqrt(np.diag(inv(J.T @ J + 1e-12 * np.eye(3))) * s2)
    return r.x, sd, np.median(np.abs(r.fun)), np.median(np.abs(sampson(E0, x0, x1)))


print(f"{a.seq}: {len(d)} stereo pairs over {t[-1]:.0f} s ({len(d) / max(t[-1], 1):.1f}/s); angles deg [toe, baseline, third] +- std")
x, sd, r1, r0 = fit(np.ones(len(d), bool))
print(f"  whole walk  {np.round(x, 3)} +- {np.round(sd, 3)}  median Sampson {r0:.2f} -> {r1:.2f} px")
for b0 in np.arange(0, t[-1], a.block):
    m = (t >= b0) & (t < b0 + a.block)
    if m.sum() < 30:
        continue
    x, sd, r1, r0 = fit(m)
    print(f"  {b0:5.0f}-{b0 + a.block:<5.0f} s n {m.sum():4d}  {np.round(x, 3)} +- {np.round(sd, 3)}  Sampson {r0:.2f} -> {r1:.2f} px")
