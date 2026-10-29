"""Fit the IMU-camera time offset and a small IMU<-camera rotation correction from the data itself (no ground truth).

Each camera's frame-to-frame rotation comes from vision alone (KLT tracks, essential matrix); the same interval's rotation
comes from integrating the gyro. With the factory extrinsic R_ic (imu<-cam) the two must satisfy
    R_cam(k<-k+1) = R_ic^T R_imu(t_k + dt <- t_k+1 + dt) R_ic,
so a least-squares fit over many head turns gives dt and a correction Exp(d) R_ic (d in the IMU frame), with one gyro bias
per minute absorbing the slow bias. visloc-rs found ~4.6 ms and 0.3-0.7 deg on these devices; a heading drift is what an
uncorrected error of that size produces.
usage: python calib_fit.py R_01_easy R_02_easy ... [--secs 180] [--cams 0 1]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot, Slerp

ap = argparse.ArgumentParser()
ap.add_argument("seqs", nargs="+")
ap.add_argument("--secs", type=float, default=180.0, help="seconds used from the start of each walk")
ap.add_argument("--step", type=int, default=2, help="frame gap of a pair (20 Hz frames)")
ap.add_argument("--imu_file", default="imu.txt", help="imu_rect.txt to fit on the factory-rectified IMU")
ap.add_argument("--cams", type=int, nargs="+", default=[0, 1])
ap.add_argument("--min_deg", type=float, default=1.5, help="pairs rotating less than this carry no calibration signal")
a = ap.parse_args()
ROOT = Path.home() / "paper/lamaria_data/training"


def vision_pairs(seq, cam):
    """(t_k, t_k+1, R cam_k<-cam_k+1) from KLT + essential matrix, rotating pairs only."""
    base = ROOT / seq
    c = yaml.safe_load(open(base / f"calib_cam{cam}.yaml"))
    fx, fy, cx, cy = c["calibration"][:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    rows = np.loadtxt(base / seq / "aria" / f"cam{cam}" / "data.csv", delimiter=",", dtype=str)
    rows = rows[(rows[:, 0].astype(np.int64) - int(rows[0, 0])) / 1e9 < a.secs]
    out = []
    for k in range(0, len(rows) - a.step, a.step):
        im0 = cv2.imread(str(base / seq / "aria" / f"cam{cam}" / "data" / rows[k, 1]), cv2.IMREAD_GRAYSCALE)
        im1 = cv2.imread(str(base / seq / "aria" / f"cam{cam}" / "data" / rows[k + a.step, 1]), cv2.IMREAD_GRAYSCALE)
        p0 = cv2.goodFeaturesToTrack(im0, 400, 0.01, 12)
        if p0 is None or len(p0) < 40:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(im0, im1, p0, None, winSize=(21, 21), maxLevel=3)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(im1, im0, p1, None, winSize=(21, 21), maxLevel=3)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - p0, axis=2).ravel() < 0.5)
        if ok.sum() < 40:
            continue
        E, inl = cv2.findEssentialMat(p0[ok], p1[ok], K, cv2.RANSAC, 0.999, 0.75)
        if E is None or E.shape != (3, 3) or inl.sum() < 40:
            continue
        _, R, _, _ = cv2.recoverPose(E, p0[ok], p1[ok], K, mask=inl)    # x1 = R x0 + t: R is cam_k+1 <- cam_k
        if np.degrees(Rot.from_matrix(R).magnitude()) < a.min_deg:
            continue
        out.append((int(rows[k, 0]) / 1e9, int(rows[k + a.step, 0]) / 1e9, R.T))
    return out, np.array(c["Tic"], dtype=float)[:3, :3]


def gyro_attitude(seq):
    """Slerp over world<-imu(t) from integrating the raw gyro (bias handled in the fit)."""
    d = np.loadtxt(ROOT / seq / a.imu_file)
    t, w = d[:, 0], d[:, 1:4]
    R = [Rot.identity()]
    for i in range(1, len(t)):
        R.append(R[-1] * Rot.from_rotvec(0.5 * (w[i - 1] + w[i]) * (t[i] - t[i - 1])))
    return Slerp(t, Rot.concatenate(R))


data = []          # (seq index, cam, t0, t1, R_cam, R_ic)
att = []
for si, seq in enumerate(a.seqs):
    att.append(gyro_attitude(seq))
    for cam in a.cams:
        pairs, Ric = vision_pairs(seq, cam)
        data += [(si, cam, t0, t1, Rc, Ric) for t0, t1, Rc in pairs]
        print(f"{seq} cam{cam}: {len(pairs)} rotating pairs", flush=True)
t_first = [min(d[2] for d in data if d[0] == si) for si in range(len(a.seqs))]
seg = np.array([int((d[2] - t_first[d[0]]) // 60) for d in data])          # one gyro bias per walk-minute
seg_key = {k: j for j, k in enumerate(sorted(set(zip([d[0] for d in data], seg))))}
bidx = np.array([seg_key[(d[0], s)] for d, s in zip(data, seg)])
t0s, t1s = np.array([d[2] for d in data]), np.array([d[3] for d in data])
Rcs = Rot.from_matrix(np.array([d[4] for d in data]))
Rics = Rot.from_matrix(np.array([d[5] for d in data]))
sis, camv = np.array([d[0] for d in data]), np.array([d[1] for d in data])
cams = sorted(set(a.cams))


def residual(x):
    dt = x[0] * 1e-3                                                      # ms -> s
    dR = {c: Rot.from_rotvec(x[1 + 3 * j: 4 + 3 * j] * np.pi / 180) for j, c in enumerate(cams)}   # deg
    bias = x[1 + 3 * len(cams):].reshape(-1, 3) * 1e-3                    # mrad/s
    r = np.empty((len(data), 3))
    for si in range(len(a.seqs)):
        m = sis == si
        Ra = att[si](np.clip(t0s[m] + dt, att[si].times[0], att[si].times[-1]))
        Rb = att[si](np.clip(t1s[m] + dt, att[si].times[0], att[si].times[-1]))
        Rimu = (Ra.inv() * Rb) * Rot.from_rotvec(-bias[bidx[m]] * (t1s[m] - t0s[m])[:, None])
        for c in cams:
            mc = camv[m] == c
            Ric = dR[c] * Rics[m][mc]
            pred = Ric.inv() * Rimu[mc] * Ric
            r[np.where(m)[0][mc]] = (Rcs[m][mc].inv() * pred).as_rotvec()
    return np.degrees(r).ravel()


x0 = np.zeros(1 + 3 * len(cams) + 3 * len(seg_key))
r0 = residual(x0).reshape(-1, 3)
sol = least_squares(residual, x0, loss="soft_l1", f_scale=0.3, x_scale="jac")
r1 = sol.fun.reshape(-1, 3)
print(f"\n{len(data)} pairs, {len(seg_key)} bias segments")
print(f"residual median: factory {np.median(np.linalg.norm(r0, axis=1)):.3f} deg -> fitted {np.median(np.linalg.norm(r1, axis=1)):.3f} deg")
print(f"time offset dt = {sol.x[0]:+.2f} ms  (image at t matches the IMU at t + dt)")
for j, c in enumerate(cams):
    v = sol.x[1 + 3 * j: 4 + 3 * j]
    print(f"cam{c} rotation correction (IMU frame) = [{v[0]:+.3f} {v[1]:+.3f} {v[2]:+.3f}] deg, |{np.linalg.norm(v):.3f}| deg")
np.save(f"calib_fit_{a.imu_file[:-4]}_{'_'.join(a.seqs)}.npy", sol.x[:1 + 3 * len(cams)])
