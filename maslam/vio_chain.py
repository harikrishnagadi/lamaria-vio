"""Chained-window precision VIO (incremental) — consolidated v2.

Dual-cam KLT smart factors + full-rate CombinedImuFactors, sequential
overlapping windows. Window 0: init-frame gravity pre-correction + online
camera-IMU extrinsic refinement (constant Tic rotation error appears as
b_a ~ -delta x f(t); solved by LSQ, Tic rotated, window re-solved).
MapAnything relative poses = metric scale anchors (non-robust).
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
ap.add_argument("--init", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--subsample", type=int, default=2)
ap.add_argument("--cams", default="0,1")
ap.add_argument("--win", type=int, default=300)
ap.add_argument("--stride", type=int, default=150)
ap.add_argument("--min_track", type=int, default=8)
ap.add_argument("--no_extrefine", action="store_true")
ap.add_argument("--no_ma", action="store_true", help="disable MapAnything scale anchors")
a = ap.parse_args()
base = f"{a.data_root}/{a.seq}"

# ---- frames ----
stamps, paths = {}, {}
for cam in [int(c) for c in a.cams.split(",")]:
    ss = []
    for line in open(f"{base}/camstamp_cam{cam}.txt"):
        t, name = line.split()
        ss.append((float(t), f"{base}/{a.seq}/aria/cam{cam}/data/{name}"))
    ss = ss[:: a.subsample]
    stamps[cam] = [s[0] for s in ss]
    paths[cam] = [s[1] for s in ss]
cams = sorted(paths)
ts = np.array(stamps[cams[0]])
n = len(ts)

# ---- calibration ----
Ks, bps = {}, {}
for cam in cams:
    c = yaml.safe_load(open(f"{base}/calib_cam{cam}.yaml"))
    fx, fy, cx, cy = c["calibration"][:4]
    Ks[cam] = gtsam.Cal3_S2(fx, fy, 0.0, cx, cy)
    T = np.array(c["Tic"], dtype=np.float64)
    # BAKED extrinsic fix: device-constant ~2.9deg Tic rotation error (pinhole
    # rectification frame vs factory fisheye frame), measured independently on
    # R_01 [0.0089,-0.0476,0.0174] and R_03 [0.0126,-0.0537,0.0166] via online
    # refinement — applied as the refinement does: bps <- R(-delta) * bps
    EXT_FIX = np.array([0.01074, -0.05062, 0.01700])
    Rd_fix = Rotation.from_rotvec(-EXT_FIX).as_matrix()
    bps[cam] = gtsam.Pose3(gtsam.Rot3(Rd_fix @ T[:3, :3]), gtsam.Point3(*(Rd_fix @ T[:3, 3])))

# ---- init trajectory + gravity pre-correction ----
tr = np.loadtxt(a.init)
tt = tr[:, 0].copy(); tt = np.where(tt > 1e7, tt / 1e9, tt)
sl = Slerp(tt, Rotation.from_quat(tr[:, 4:8]))
keep = [i for i in range(n) if tt[0] <= ts[i] <= tt[-1]][30:]   # skip overexposed startup
ts = ts[keep]; n = len(keep)
for cam in cams:
    paths[cam] = [paths[cam][i] for i in keep]

imu = IMUHandler(f"{base}/imu.txt")
m20 = (imu.t >= ts[0]) & (imu.t <= ts[0] + 30.0) & (imu.t >= tt[0]) & (imu.t <= tt[-1])
acc_s, t_s = imu.accel[m20], imu.t[m20]
Rwb_s = sl(np.clip(t_s, tt[0], tt[-1])).as_matrix()
up = np.einsum("nij,nj->ni", Rwb_s, acc_s)
qs = np.abs(np.linalg.norm(acc_s, axis=1) - 9.8065) < 0.25
if qs.sum() < 50:
    qs = np.argsort(np.abs(np.linalg.norm(acc_s, axis=1) - 9.8065))[:200]
u = up[qs].mean(0); u /= np.linalg.norm(u)
ez = np.array([0.0, 0.0, 1.0])
ax = np.cross(u, ez)
if np.linalg.norm(ax) > 1e-8:
    Rc = Rotation.from_rotvec(ax / np.linalg.norm(ax) * np.arccos(np.clip(u @ ez, -1, 1))).as_matrix()
else:
    Rc = np.eye(3)
print(f"init-frame gravity tilt {np.degrees(np.arccos(np.clip(u @ ez, -1, 1))):.2f} deg -> corrected", flush=True)

def init_pose(i):
    return Rc @ sl([ts[i]]).as_matrix()[0], Rc @ np.array([np.interp(ts[i], tt, tr[:, k]) for k in (1, 2, 3)])

# ---- tracks ----
t0 = time.time()
tracks = track_sequence(paths, min_len=a.min_track)
print(f"{n} frames, {len(tracks)} tracks in {time.time()-t0:.0f}s", flush=True)

ZERO_BIAS = gtsam.imuBias.ConstantBias(np.zeros(3), np.zeros(3))
BIAS_W0 = gtsam.noiseModel.Diagonal.Sigmas(np.r_[0.08 * np.ones(3), 0.008 * np.ones(3)])
BIAS_TRACK = gtsam.noiseModel.Isotropic.Sigma(6, 5e-3)
MA_NOISE = gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.deg2rad(8.0) * np.ones(3), 0.20 * np.ones(3)])

sol_pose, sol_vel, sol_bias = {}, {}, {}
bias_cur = ZERO_BIAS
t_all = time.time()
w0 = 0
while w0 < n - 10:
    w1 = min(w0 + a.win, n)
    g = gtsam.NonlinearFactorGraph()
    vals = gtsam.Values()
    for i in range(w0, w1):
        if i in sol_pose:
            pose_i, vel_i = sol_pose[i], sol_vel[i]
        elif w0 == 0:
            R_, P_ = init_pose(i)
            pose_i = gtsam.Pose3(gtsam.Rot3(R_), gtsam.Point3(*P_))
            if i == 0:
                vel_i = np.zeros(3)
            else:
                j0, j1 = max(i - 1, 0), min(i + 1, a.win - 1)
                vel_i = (init_pose(j1)[1] - init_pose(j0)[1]) / (ts[j1] - ts[j0])
        else:
            pim = imu.preintegrate(ts[i - 1], ts[i], bias_cur)
            nav = pim.predict(gtsam.NavState(pose_i, vel_i), bias_cur)
            pose_i, vel_i = nav.pose(), np.asarray(nav.velocity())
        vals.insert(X(i), pose_i)
        vals.insert(V(i), vel_i)
        vals.insert(B(i), sol_bias.get(i, bias_cur))
    if w0 == 0:
        g.push_back(gtsam.PriorFactorPose3(X(0), vals.atPose3(X(0)),
            gtsam.noiseModel.Diagonal.Sigmas(np.array([0.05, 0.05, 1e-3, 1e-4, 1e-4, 1e-4]))))
        g.push_back(gtsam.PriorFactorVector(V(0), np.zeros(3), gtsam.noiseModel.Isotropic.Sigma(3, 0.05)))
        g.push_back(gtsam.PriorFactorConstantBias(B(0), ZERO_BIAS, BIAS_W0))
    else:
        for i in range(w0, min(w0 + a.win - a.stride, w1)):
            g.push_back(gtsam.PriorFactorPose3(X(i), sol_pose[i],
                gtsam.noiseModel.Diagonal.Sigmas(np.r_[2e-3 * np.ones(3), 2e-3 * np.ones(3)])))
        g.push_back(gtsam.PriorFactorVector(V(w0), sol_vel[w0], gtsam.noiseModel.Isotropic.Sigma(3, 0.05)))
        g.push_back(gtsam.PriorFactorConstantBias(B(w0), sol_bias[w0], BIAS_TRACK))
    # MapAnything metric scale anchors (non-robust: must hold at large residuals)
    kk = np.unique(np.clip(np.searchsorted(tt, ts[w0:w1]), 0, len(tt) - 1)) if not a.no_ma else np.array([0])
    for ka, kb in zip(kk[:-1], kk[1:]):
        ia = int(np.argmin(np.abs(ts - tt[ka]))); ib = int(np.argmin(np.abs(ts - tt[kb])))
        if not (w0 <= ia < ib < w1):
            continue
        Ta = np.eye(4); Ta[:3, :3] = Rotation.from_quat(tr[ka, 4:8]).as_matrix(); Ta[:3, 3] = tr[ka, 1:4]
        Tb = np.eye(4); Tb[:3, :3] = Rotation.from_quat(tr[kb, 4:8]).as_matrix(); Tb[:3, 3] = tr[kb, 1:4]
        Trel = np.linalg.inv(Ta) @ Tb
        g.push_back(gtsam.BetweenFactorPose3(X(ia), X(ib),
            gtsam.Pose3(gtsam.Rot3(Trel[:3, :3]), gtsam.Point3(*Trel[:3, 3])), MA_NOISE))
    for i in range(w0 + 1, w1):
        pim = imu.preintegrate(ts[i - 1], ts[i], sol_bias.get(i - 1, bias_cur))
        g.push_back(gtsam.CombinedImuFactor(X(i - 1), V(i - 1), X(i), V(i), B(i - 1), B(i), pim))

    clips = []
    for tid, (cam, obs) in tracks.items():
        clip = [(fi, u_, v_) for fi, u_, v_ in obs if w0 <= fi < w1]
        if len(clip) >= 6:
            clips.append((cam, clip))

    def graph_with(subset, sig):
        gg = gtsam.NonlinearFactorGraph()
        for k in range(g.size()):
            gg.push_back(g.at(k))
        sp = gtsam.SmartProjectionParams()
        sp.setDegeneracyMode(gtsam.DegeneracyMode.ZERO_ON_DEGENERACY)
        pxn = gtsam.noiseModel.Isotropic.Sigma(2, sig)
        fs = []
        for cam, clip in subset:
            f = gtsam.SmartProjectionPose3Factor(pxn, Ks[cam], bps[cam], sp)
            for fi, u_, v_ in clip:
                f.add(gtsam.Point2(u_, v_), X(fi))
            gg.push_back(f)
            fs.append((f, len(clip)))
        return gg, fs

    SIG_A = 3.0
    def two_pass(v0):
        gg, fs = graph_with(clips, SIG_A)
        lm = gtsam.LevenbergMarquardtParams(); lm.setMaxIterations(12)
        r1 = gtsam.LevenbergMarquardtOptimizer(gg, v0, lm).optimize()
        scored = []
        for (cam, clip), (f, m) in zip(clips, fs):
            e = f.error(r1) / m
            px = np.sqrt(2.0 * max(e, 0)) * SIG_A
            if px > 0:
                scored.append((px, cam, clip))
        scored.sort(key=lambda x: x[0])
        keepc = [(cam, clip) for px, cam, clip in scored if px < 4.0]
        gg2, _ = graph_with(keepc, 1.0)
        lm = gtsam.LevenbergMarquardtParams(); lm.setMaxIterations(15)
        r2 = gtsam.LevenbergMarquardtOptimizer(gg2, r1, lm).optimize()
        return r2, gg2, len(keepc)

    res, gg, n_sf = two_pass(vals)
    if w0 == 0 and not a.no_extrefine:
        # online extrinsic refinement: b_a ~ [f]x delta with f = R_bw @ [0,0,+g]
        for it_e in range(4):
            A_rows, b_rows = [], []
            for i in range(w0, w1, 10):
                bb = np.asarray(res.atConstantBias(B(i)).accelerometer())
                Rwb = res.atPose3(X(i)).rotation().matrix()
                f_b = Rwb.T @ np.array([0.0, 0.0, 9.8065])
                Fx = np.array([[0, -f_b[2], f_b[1]], [f_b[2], 0, -f_b[0]], [-f_b[1], f_b[0], 0]])
                A_rows.append(Fx)
                b_rows.append(bb)
            A = np.vstack(A_rows); rhs = np.concatenate(b_rows)
            delta, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            ang = np.degrees(np.linalg.norm(delta))
            bnorm = np.linalg.norm(rhs.reshape(-1, 3), axis=1).mean()
            print(f"    [ext-refine {it_e}] mean|b_a| {bnorm:.3f}, delta {ang:.2f} deg, vec {np.round(delta, 5).tolist()}", flush=True)
            if ang < 0.25:
                break
            Rd = Rotation.from_rotvec(-delta).as_matrix()
            for cam in list(bps):
                Tb = bps[cam].matrix()
                bps[cam] = gtsam.Pose3(gtsam.Rot3(Rd @ Tb[:3, :3]), gtsam.Point3(*(Rd @ Tb[:3, 3])))
            v2 = gtsam.Values()
            for i in range(w0, w1):
                v2.insert(X(i), res.atPose3(X(i)))
                v2.insert(V(i), res.atVector(V(i)))
                v2.insert(B(i), ZERO_BIAS)
            res, gg, n_sf = two_pass(v2)

    for i in range(w0, w1):
        sol_pose[i] = res.atPose3(X(i))
        sol_vel[i] = np.asarray(res.atVector(V(i)))
        sol_bias[i] = res.atConstantBias(B(i))
    bias_cur = sol_bias[w1 - 1]
    ba = np.linalg.norm(np.asarray(bias_cur.accelerometer()))
    bg = np.linalg.norm(np.asarray(bias_cur.gyroscope()))
    print(f"[win {w0}-{w1}] {n_sf} smart survivors, err {gg.error(res):.1f}, acc_b {ba:.3f} gyr_b {bg:.4f} "
          f"({time.time()-t_all:.0f}s)", flush=True)
    if w1 >= n:
        break
    w0 += a.stride

with open(a.out, "w") as fo:
    for i in range(n):
        if i not in sol_pose:
            continue
        P = sol_pose[i]
        q = Rotation.from_matrix(P.rotation().matrix()).as_quat()
        t_ = np.asarray(P.translation())
        fo.write(f"{int(ts[i]*1e9)} {t_[0]:.6f} {t_[1]:.6f} {t_[2]:.6f} "
                 f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
print("VIOCHAIN_DONE", flush=True)
