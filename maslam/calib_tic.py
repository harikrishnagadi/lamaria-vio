"""FIX 7: GT-free camera-IMU rotation (and time offset) calibration on a dynamic sequence.

Hand-eye on relative rotations (VINS-Mono InitialEXRotation style): for frame pairs (k, k+d),
vision gives R_c (5-pt essential + recoverPose on KLT tracks), the gyro gives R_b, and
R_b = R_ic R_c R_ic^T. Solved as a robust quaternion null-space problem, swept over td.
Prints EXT_FIX in vio_isam.py's convention (Rd = R(-EXT_FIX) left-multiplies factory Tic).

usage: python calib_tic.py --seq R_08_hard [--cam 0] [--gap 2]
"""
import argparse

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("--seq", required=True)
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--gap", type=int, default=2, help="frame gap per pair (20 fps)")
ap.add_argument("--min_deg", type=float, default=2.0, help="min gyro rotation per pair")
ap.add_argument("--max_pairs", type=int, default=3000)
a = ap.parse_args()
base = f"{a.data_root}/{a.seq}"

c = yaml.safe_load(open(f"{base}/calib_cam{a.cam}.yaml"))
fx, fy, cx, cy = c["calibration"][:4]
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
R_ic_fac = np.array(c["Tic"], dtype=np.float64)[:3, :3]
EXT_FIX_V4 = np.array([0.01074, -0.05062, 0.01700])

imu = np.loadtxt(f"{base}/imu.txt")
it, gyr = imu[:, 0], imu[:, 1:4]
# gyro bias from the first second (sequences start static); negligible vs 1 deg over 0.1 s anyway
bg = gyr[it < it[0] + 1.0].mean(0)

frames = [l.split() for l in open(f"{base}/camstamp_cam{a.cam}.txt")]
ts = np.array([float(t) for t, _ in frames])
paths = [f"{base}/{a.seq}/aria/cam{a.cam}/data/{n}" for _, n in frames]


def gyro_rot(t0, t1):
    """R_{b(t0) b(t1)} by integrating bias-corrected gyro (zero-order hold at 1 kHz)."""
    i0, i1 = np.searchsorted(it, t0), np.searchsorted(it, t1)
    R = np.eye(3)
    for i in range(max(i0, 1), i1 + 1):
        lo, hi = max(it[i - 1], t0), min(it[i], t1)
        if hi > lo:
            R = R @ Rotation.from_rotvec((gyr[i - 1] - bg) * (hi - lo)).as_matrix()
    return R


# ---- pick pairs with real rotation (gyro-screened, so vision only runs where it matters) ----
cand = [k for k in range(0, len(ts) - a.gap, a.gap)
        if np.degrees(np.linalg.norm(Rotation.from_matrix(gyro_rot(ts[k], ts[k + a.gap])).as_rotvec())) > a.min_deg]
if len(cand) > a.max_pairs:
    cand = list(np.array(cand)[np.linspace(0, len(cand) - 1, a.max_pairs).astype(int)])
print(f"{a.seq} cam{a.cam}: {len(ts)} frames, {len(cand)} pairs with >{a.min_deg} deg rotation", flush=True)

LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
pairs = []  # (k, R_{c_k c_k+d})
for k in cand:
    i0 = cv2.imread(paths[k], cv2.IMREAD_GRAYSCALE)
    i1 = cv2.imread(paths[k + a.gap], cv2.IMREAD_GRAYSCALE)
    p0 = cv2.goodFeaturesToTrack(i0, 400, 0.01, 8)
    if p0 is None or len(p0) < 40:
        continue
    p1, st, _ = cv2.calcOpticalFlowPyrLK(i0, i1, p0, None, **LK)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(i1, i0, p1, None, **LK)
    ok = (st[:, 0] == 1) & (stb[:, 0] == 1) & (np.linalg.norm(pb - p0, axis=2)[:, 0] < 0.5)
    if ok.sum() < 40:
        continue
    E, m = cv2.findEssentialMat(p0[ok], p1[ok], K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        continue
    n_in, R, t, m2 = cv2.recoverPose(E, p0[ok], p1[ok], K, mask=m)
    if n_in < 30:
        continue
    pairs.append((k, R.T))  # recoverPose: x1 = R x0 + t  ->  R_{c0 c1} = R^T
print(f"{len(pairs)} pairs survived vision", flush=True)


def solve(Rbs, Rcs, w=None):
    """min || q_b (x) q_ic - q_ic (x) q_c || -> smallest right singular vector."""
    def L(q):  # left-multiplication matrix, q = [w x y z]
        w_, x, y, z = q
        return np.array([[w_, -x, -y, -z], [x, w_, -z, y], [y, z, w_, -x], [z, -y, x, w_]])

    def Rm(q):  # right-multiplication matrix
        w_, x, y, z = q
        return np.array([[w_, -x, -y, -z], [x, w_, z, -y], [y, -z, w_, x], [z, y, -x, w_]])

    w = np.ones(len(Rbs)) if w is None else w
    A = []
    for Rb, Rc, wi in zip(Rbs, Rcs, w):
        qb = Rotation.from_matrix(Rb).as_quat()[[3, 0, 1, 2]]
        qc = Rotation.from_matrix(Rc).as_quat()[[3, 0, 1, 2]]
        A.append(wi * (L(qb) - Rm(qc)))
    q = np.linalg.svd(np.vstack(A))[2][-1]
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def resid(R_ic, Rbs, Rcs):
    return np.array([np.degrees(np.linalg.norm(Rotation.from_matrix(Rb.T @ R_ic @ Rc @ R_ic.T).as_rotvec()))
                     for Rb, Rc in zip(Rbs, Rcs)])


Rcs = [R for _, R in pairs]
best = None
for td in np.arange(-0.015, 0.0151, 0.001):  # imu_time = cam_time + td
    Rbs = [gyro_rot(ts[k] + td, ts[k + a.gap] + td) for k, _ in pairs]
    R_ic = solve(Rbs, Rcs)
    for _ in range(3):  # Huber-style reweighting
        r = resid(R_ic, Rbs, Rcs)
        R_ic = solve(Rbs, Rcs, np.minimum(1.0, 0.5 / np.maximum(r, 1e-6)))
    r = resid(R_ic, Rbs, Rcs)
    if best is None or np.median(r) < best[0]:
        best = (np.median(r), td, R_ic, r)

med, td, R_ic, r = best
ext_fix = -Rotation.from_matrix(R_ic @ R_ic_fac.T).as_rotvec()
R_v4 = Rotation.from_rotvec(-EXT_FIX_V4).as_matrix() @ R_ic_fac
d_v4 = np.degrees(np.linalg.norm(Rotation.from_matrix(R_ic @ R_v4.T).as_rotvec()))
print(f"td = {td*1e3:+.0f} ms | median residual {med:.3f} deg (p90 {np.percentile(r, 90):.3f}) over {len(r)} pairs")
print(f"factory Tic residual: {np.median(resid(R_ic_fac, [gyro_rot(ts[k]+td, ts[k+a.gap]+td) for k,_ in pairs], Rcs)):.3f} deg")
print(f"EXT_FIX (this cam) = [{ext_fix[0]:.5f}, {ext_fix[1]:.5f}, {ext_fix[2]:.5f}]  |{np.degrees(np.linalg.norm(ext_fix)):.2f} deg| vs factory")
print(f"current v4 EXT_FIX = [{EXT_FIX_V4[0]:.5f}, {EXT_FIX_V4[1]:.5f}, {EXT_FIX_V4[2]:.5f}]  -> new vs v4 differ by {d_v4:.2f} deg")
np.savetxt(f"{base}/ric_cam{a.cam}.txt", R_ic, header=f"imu<-cam rotation, calib_tic.py on {a.seq}, td={td*1e3:+.0f}ms, median resid {med:.3f} deg")
print(f"saved {base}/ric_cam{a.cam}.txt")
