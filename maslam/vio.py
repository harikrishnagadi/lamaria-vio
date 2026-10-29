"""Precision VIO for LaMAria Level-I sequences (R_01-R_03).

Sub-pixel measurement layer: dual-camera KLT tracks -> GTSAM smart projection
factors (per-camera body_P_sensor) + full-rate CombinedImuFactors, batch LM,
initialized from an existing maslam trajectory. MapAnything stays upstream
(the init) and downstream (loop closure / world model) — precision comes from
pixels, robustness from the model.
"""
import argparse
import time

import gtsam
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from imu import IMUHandler
from klt_tracks import track_sequence

X = lambda i: gtsam.symbol("x", i)
V = lambda i: gtsam.symbol("v", i)
B = lambda i: gtsam.symbol("b", i)

ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="R_01_easy")
ap.add_argument("--data_root", default="/home/hari/lamaria/data/training")
ap.add_argument("--init", required=True, help="maslam trajectory for initialization (8-col, ns or s)")
ap.add_argument("--out", required=True)
ap.add_argument("--subsample", type=int, default=2, help="20Hz -> 10Hz")
ap.add_argument("--cams", default="0,1")
ap.add_argument("--px_sigma", type=float, default=1.0)
ap.add_argument("--min_track", type=int, default=6)
ap.add_argument("--max_frames", type=int, default=0)
a = ap.parse_args()
base = f"{a.data_root}/{a.seq}"

# ---- frames (both cams share timestamps) ----
stamps, paths = {}, {}
for cam in [int(c) for c in a.cams.split(",")]:
    ss = []
    for line in open(f"{base}/camstamp_cam{cam}.txt"):
        t, name = line.split()
        ss.append((float(t), f"{base}/{a.seq}/aria/cam{cam}/data/{name}"))
    ss = ss[:: a.subsample]
    if a.max_frames:
        ss = ss[: a.max_frames]
    stamps[cam] = [s[0] for s in ss]
    paths[cam] = [s[1] for s in ss]
cams = sorted(paths)
ts = np.array(stamps[cams[0]])
n = len(ts)
print(f"{n} frames @ {1/np.median(np.diff(ts)):.1f} Hz, cams {cams}", flush=True)

# ---- calibration ----
Ks, bps = {}, {}
for cam in cams:
    c = yaml.safe_load(open(f"{base}/calib_cam{cam}.yaml"))
    fx, fy, cx, cy = c["calibration"][:4]
    Ks[cam] = gtsam.Cal3_S2(fx, fy, 0.0, cx, cy)
    T = np.array(c["Tic"], dtype=np.float64)          # T_imu<-cam = body_P_sensor
    bps[cam] = gtsam.Pose3(gtsam.Rot3(T[:3, :3]), gtsam.Point3(*T[:3, 3]))

# ---- initialization trajectory (slerp to frame timestamps) ----
tr = np.loadtxt(a.init)
tt = tr[:, 0].copy(); tt = np.where(tt > 1e7, tt / 1e9, tt)
sl = Slerp(tt, Rotation.from_quat(tr[:, 4:8]))
lo, hi = tt[0], tt[-1]
fidx = [i for i in range(n) if lo <= ts[i] <= hi]
ts, n = ts[fidx], len(fidx)
for cam in cams:
    paths[cam] = [paths[cam][i] for i in fidx]
Rw = sl(ts).as_matrix()
Pw = np.vstack([np.interp(ts, tt, tr[:, k]) for k in (1, 2, 3)]).T
vel = np.gradient(Pw, ts, axis=0)

# ---- KLT tracks ----
t0 = time.time()
tracks = track_sequence(paths, min_len=a.min_track)
print(f"{len(tracks)} tracks (len>={a.min_track}) in {time.time()-t0:.0f}s", flush=True)

# ---- graph ----
imu = IMUHandler(f"{base}/imu.txt")
g = gtsam.NonlinearFactorGraph()   # base: priors + IMU
vals = gtsam.Values()
b0 = gtsam.imuBias.ConstantBias(np.zeros(3), np.zeros(3))
pose0 = gtsam.Pose3(gtsam.Rot3(Rw[0]), gtsam.Point3(*Pw[0]))
g.push_back(gtsam.PriorFactorPose3(X(0), pose0,
    gtsam.noiseModel.Diagonal.Sigmas(np.array([0.05, 0.05, 1e-3, 1e-4, 1e-4, 1e-4]))))
g.push_back(gtsam.PriorFactorVector(V(0), vel[0], gtsam.noiseModel.Isotropic.Sigma(3, 0.1)))
g.push_back(gtsam.PriorFactorConstantBias(B(0), b0, gtsam.noiseModel.Isotropic.Sigma(6, 1e-2)))
for i in range(n):
    vals.insert(X(i), gtsam.Pose3(gtsam.Rot3(Rw[i]), gtsam.Point3(*Pw[i])))
    vals.insert(V(i), vel[i])
    vals.insert(B(i), b0)
for i in range(1, n):
    pim = imu.preintegrate(ts[i - 1], ts[i], b0)
    g.push_back(gtsam.CombinedImuFactor(X(i - 1), V(i - 1), X(i), V(i), B(i - 1), B(i), pim))

def build_graph(dyn_thresh, robust):
    gg = gtsam.NonlinearFactorGraph()
    for k in range(g_base.size()):
        gg.push_back(g_base.at(k))
    sp = gtsam.SmartProjectionParams()
    sp.setDegeneracyMode(gtsam.DegeneracyMode.ZERO_ON_DEGENERACY)
    if dyn_thresh > 0:
        sp.setDynamicOutlierRejectionThreshold(dyn_thresh)
    pxn = gtsam.noiseModel.Isotropic.Sigma(2, robust)   # sigma schedule = graduated smoothing
    for tid, (cam, obs) in tracks.items():
        f = gtsam.SmartProjectionPose3Factor(pxn, Ks[cam], bps[cam], sp)
        for fi, u, v in obs:
            f.add(gtsam.Point2(u, v), X(fi))
        gg.push_back(f)
    return gg

g_base = g   # IMU + priors only
res = vals
# graduated non-convexity: loosen -> tighten so wrong init cannot reject good pixels
for rnd, (dyn, rob, iters) in enumerate([(100.0, 3.0, 20), (20.0, 1.5, 20), (6.0, 1.0, 30)]):
    gg = build_graph(dyn, rob)
    lm = gtsam.LevenbergMarquardtParams()
    lm.setMaxIterations(iters)
    t0 = time.time()
    e0 = gg.error(res)
    res = gtsam.LevenbergMarquardtOptimizer(gg, res, lm).optimize()
    print(f"[round {rnd}] dyn={dyn} huber={rob}: error {e0:.1f} -> {gg.error(res):.1f} "
          f"({gg.size()} factors, {time.time()-t0:.0f}s)", flush=True)

with open(a.out, "w") as fo:
    for i in range(n):
        P = res.atPose3(X(i))
        q = Rotation.from_matrix(P.rotation().matrix()).as_quat()
        t_ = P.translation()
        fo.write(f"{int(ts[i]*1e9)} {t_[0]:.6f} {t_[1]:.6f} {t_[2]:.6f} "
                 f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
print("VIO_DONE", flush=True)
