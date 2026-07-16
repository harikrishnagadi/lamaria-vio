"""Incremental precision VIO — iSAM2, frame-at-a-time (deterministic, no windows).

Classical estimator topology: one frame at a time, explicit landmarks
(GenericProjectionFactor with per-camera body_P_sensor incl. the baked
2.9-deg extrinsic fix), full-rate CombinedImuFactors, gravity-aligned static
start. No init trajectory, no batch windows, no basins.
"""
import argparse
import time

import gtsam
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from imu import IMUHandler
from klt_tracks import track_sequence

X = lambda i: gtsam.symbol("x", i)
V = lambda i: gtsam.symbol("v", i)
B = lambda i: gtsam.symbol("b", i)
L = lambda j: gtsam.symbol("l", j)

ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="R_01_easy")
ap.add_argument("--data_root", default="/home/hari/lamaria/data/training")
ap.add_argument("--out", required=True)
ap.add_argument("--subsample", type=int, default=2)
ap.add_argument("--cams", default="0,1")
ap.add_argument("--min_track", type=int, default=8)
ap.add_argument("--skip", type=int, default=10)
ap.add_argument("--no_extfix", action="store_true")
a = ap.parse_args()
base = f"{a.data_root}/{a.seq}"

# ---- frames ----
stamps, paths = {}, {}
for cam in [int(c) for c in a.cams.split(",")]:
    ss = []
    for line in open(f"{base}/camstamp_cam{cam}.txt"):
        t, name = line.split()
        ss.append((float(t), f"{base}/{a.seq}/aria/cam{cam}/data/{name}"))
    ss = ss[:: a.subsample][a.skip:]
    stamps[cam] = [s[0] for s in ss]
    paths[cam] = [s[1] for s in ss]
cams = sorted(paths)
ts = np.array(stamps[cams[0]])
n = len(ts)

# ---- calibration (+ baked extrinsic fix) ----
EXT_FIX = np.array([0.01074, -0.05062, 0.01700])
Ks, bps = {}, {}
for cam in cams:
    c = yaml.safe_load(open(f"{base}/calib_cam{cam}.yaml"))
    fx, fy, cx, cy = c["calibration"][:4]
    Ks[cam] = gtsam.Cal3_S2(fx, fy, 0.0, cx, cy)
    T = np.array(c["Tic"], dtype=np.float64)
    if not a.no_extfix:
        Rd = Rotation.from_rotvec(-EXT_FIX).as_matrix()
        T = np.block([[Rd @ T[:3, :3], (Rd @ T[:3, 3]).reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]])
    bps[cam] = gtsam.Pose3(gtsam.Rot3(T[:3, :3]), gtsam.Point3(*T[:3, 3]))

# ---- tracks (precomputed) ----
t0 = time.time()
tracks = track_sequence(paths, min_len=a.min_track)
obs_by_frame = {}
track_obs = {}          # tid -> list[(fi, cam, u, v)] in frame order
for tid, (cam, obs) in tracks.items():
    for fi, u, v in obs:
        obs_by_frame.setdefault(fi, []).append((tid, cam, u, v))
        track_obs.setdefault(tid, []).append((fi, cam, u, v))
print(f"{n} frames, {len(tracks)} tracks in {time.time()-t0:.0f}s", flush=True)

imu = IMUHandler(f"{base}/imu.txt")

# ---- gravity-aligned static start ----
m0 = (imu.t >= ts[0] - 0.3) & (imu.t <= ts[0] + 0.7)
a0 = imu.accel[m0].mean(0)
u = a0 / np.linalg.norm(a0)
ez = np.array([0.0, 0.0, 1.0])
axv = np.cross(u, ez)
R0 = (Rotation.from_rotvec(axv / np.linalg.norm(axv) * np.arccos(np.clip(u @ ez, -1, 1))).as_matrix()
      if np.linalg.norm(axv) > 1e-9 else np.eye(3))
print(f"static start: |a0| {np.linalg.norm(a0):.3f}", flush=True)

ip = gtsam.ISAM2Params()
ip.setRelinearizeThreshold(0.05)
ip.relinearizeSkip = 10
ip.setFactorization("QR")   # Cholesky fails (Indeterminant) on the stiff IMU chain
isam = gtsam.ISAM2(ip)

g = gtsam.NonlinearFactorGraph()
vals = gtsam.Values()
pose0 = gtsam.Pose3(gtsam.Rot3(R0), gtsam.Point3(0, 0, 0))
b0 = gtsam.imuBias.ConstantBias(np.zeros(3), np.zeros(3))
g.push_back(gtsam.PriorFactorPose3(X(0), pose0,
    gtsam.noiseModel.Diagonal.Sigmas(np.array([0.03, 0.03, 1e-3, 1e-4, 1e-4, 1e-4]))))
g.push_back(gtsam.PriorFactorVector(V(0), np.zeros(3), gtsam.noiseModel.Isotropic.Sigma(3, 0.1)))
g.push_back(gtsam.PriorFactorConstantBias(B(0), b0,
    gtsam.noiseModel.Diagonal.Sigmas(np.r_[0.05 * np.ones(3), 0.005 * np.ones(3)])))
vals.insert(X(0), pose0)
vals.insert(V(0), np.zeros(3))
vals.insert(B(0), b0)
isam.update(g, vals)

PX = gtsam.noiseModel.Robust.Create(
    gtsam.noiseModel.mEstimator.Huber.Create(1.5), gtsam.noiseModel.Isotropic.Sigma(2, 1.0))
active = {}             # tid -> True (landmark in graph)
dead = set()            # tid rejected forever
n_lm = 0

def cam_pose(fi_, cam_, est_pose):
    return est_pose.compose(bps[cam_])

def try_triangulate(tid):
    """Triangulate candidate track from current estimates; activate if clean."""
    global n_lm
    obs = track_obs[tid]
    seen = [(fi, cam, u_, v_) for fi, cam, u_, v_ in obs if fi <= i]
    if len(seen) < 5 or (ts[seen[-1][0]] - ts[seen[0][0]]) < 0.4:
        return None
    # PARALLAX GATE: landmark is unconstrained without baseline (static start!)
    c_first = np.asarray(isam.calculateEstimatePose3(X(seen[0][0])).translation())
    c_last = np.asarray(isam.calculateEstimatePose3(X(seen[-1][0])).translation())
    if np.linalg.norm(c_last - c_first) < 0.30:
        return None
    try:
        poses = gtsam.Pose3Vector()
        meas = gtsam.Point2Vector()
        cam0 = seen[0][1]
        for fi, cam, u_, v_ in seen[:: max(1, len(seen) // 8)]:
            if cam != cam0:
                continue
            poses.append(isam.calculateEstimatePose3(X(fi)).compose(bps[cam]))
            meas.append(gtsam.Point2(u_, v_))
        if len(poses) < 3:
            return None
        pt = gtsam.triangulatePoint3(poses, Ks[cam0], meas, 1e-9, True)
    except Exception:
        dead.add(tid)
        return None
    # validate depth + reprojection on ALL seen obs
    for fi, cam, u_, v_ in seen:
        Tc = isam.calculateEstimatePose3(X(fi)).compose(bps[cam])
        pc = Tc.transformTo(pt)
        if pc[2] < 0.4 or pc[2] > 60.0:
            dead.add(tid)
            return None
        cammod = gtsam.PinholeCameraCal3_S2(Tc, Ks[cam])
        try:
            pr = cammod.project(pt)
        except Exception:
            dead.add(tid)
            return None
        if np.linalg.norm(np.asarray(pr) - np.array([u_, v_])) > 3.0:
            dead.add(tid)
            return None
    # activate
    gf = gtsam.NonlinearFactorGraph()
    vv = gtsam.Values()
    vv.insert(L(tid), pt)
    # weak depth-scaled prior: keeps the landmark determined at ANY true parallax
    depth0 = float(np.linalg.norm(np.asarray(pt) - c_last))
    gf.push_back(gtsam.PriorFactorPoint3(L(tid), pt,
        gtsam.noiseModel.Isotropic.Sigma(3, max(1.0, 0.5 * depth0))))
    for fi, cam, u_, v_ in seen:
        gf.push_back(gtsam.GenericProjectionFactorCal3_S2(
            gtsam.Point2(u_, v_), PX, X(fi), L(tid), Ks[cam], bps[cam]))
    active[tid] = True
    n_lm += 1
    return gf, vv

# per-frame static detection for ZUPTs (constrains the pre-motion IMU chain)
gyro_n = np.linalg.norm(imu.accel * 0, axis=1) if False else None
_gy = np.linalg.norm(np.loadtxt(f"{base}/imu.txt")[:, 1:4], axis=1)
_ac = np.linalg.norm(np.loadtxt(f"{base}/imu.txt")[:, 4:7], axis=1)
_it = np.loadtxt(f"{base}/imu.txt")[:, 0]
is_static = np.zeros(n, bool)
for _i in range(n):
    m_ = (_it >= ts[_i] - 0.3) & (_it <= ts[_i])
    if m_.sum() > 20:
        is_static[_i] = (_gy[m_].mean() < 0.05) and (_ac[m_].std() < 0.15)
print(f"static frames: {is_static.sum()}/{n}", flush=True)
ZUPT = gtsam.noiseModel.Isotropic.Sigma(3, 0.02)

t_run = time.time()
bias_est = b0
for i in range(1, n):
    pim = imu.preintegrate(ts[i - 1], ts[i], bias_est)
    prev_pose = isam.calculateEstimatePose3(X(i - 1))
    prev_vel = np.asarray(isam.calculateEstimateVector(V(i - 1)))
    nav = pim.predict(gtsam.NavState(prev_pose, prev_vel), bias_est)
    g = gtsam.NonlinearFactorGraph()
    vals = gtsam.Values()
    g.push_back(gtsam.CombinedImuFactor(X(i - 1), V(i - 1), X(i), V(i), B(i - 1), B(i), pim))
    # feather-weight regularizer: kills numerical indeterminacy of the bias block
    g.push_back(gtsam.PriorFactorConstantBias(B(i), b0,
        gtsam.noiseModel.Diagonal.Sigmas(np.r_[1.0 * np.ones(3), 0.1 * np.ones(3)])))
    if is_static[i]:
        g.push_back(gtsam.PriorFactorVector(V(i), np.zeros(3), ZUPT))
    vals.insert(X(i), nav.pose())
    vals.insert(V(i), nav.velocity())
    vals.insert(B(i), bias_est)
    isam.update(g, vals)

    # vision: attach observations of active landmarks; try to activate candidates
    gf_all = gtsam.NonlinearFactorGraph()
    vv_all = gtsam.Values()
    n_act = 0
    n_seen_active = sum(1 for tid, _, _, _ in obs_by_frame.get(i, []) if tid in active)
    for tid, cam, u_, v_ in obs_by_frame.get(i, []):
        if tid in dead:
            continue
        if tid in active:
            try:
                pt = isam.calculateEstimatePoint3(L(tid))
                Tc = isam.calculateEstimatePose3(X(i)).compose(bps[cam])
                pr = gtsam.PinholeCameraCal3_S2(Tc, Ks[cam]).project(pt)
                if np.linalg.norm(np.asarray(pr) - np.array([u_, v_])) > 8.0:
                    continue
            except Exception:
                continue
            gf_all.push_back(gtsam.GenericProjectionFactorCal3_S2(
                gtsam.Point2(u_, v_), PX, X(i), L(tid), Ks[cam], bps[cam]))
        elif n_act < 15 and n_seen_active + n_act < 60:   # landmark budget (classical VIO scale)
            r = try_triangulate(tid)
            if r is not None:
                n_act += 1
                gf, vv = r
                for k in range(gf.size()):
                    gf_all.push_back(gf.at(k))
                vv_all.insert(vv)
    if gf_all.size():
        try:
            isam.update(gf_all, vv_all)
        except Exception as e:
            print(f"  [warn] vision update failed at frame {i}: {str(e)[:60]}", flush=True)
    if i % 50 == 0:   # bias getter not wrapped; refresh via full estimate periodically
        bias_est = isam.calculateEstimate().atConstantBias(B(i))
    if i % 200 == 0:
        ba = np.linalg.norm(np.asarray(bias_est.accelerometer()))
        print(f"  frame {i}/{n} lm={n_lm} acc_b={ba:.3f} ({time.time()-t_run:.0f}s)", flush=True)

est = isam.calculateEstimate()
with open(a.out, "w") as fo:
    for i in range(n):
        P = est.atPose3(X(i))
        q = Rotation.from_matrix(P.rotation().matrix()).as_quat()
        t_ = np.asarray(P.translation())
        fo.write(f"{int(ts[i]*1e9)} {t_[0]:.6f} {t_[1]:.6f} {t_[2]:.6f} "
                 f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
print(f"VIOISAM_DONE {n} frames, {n_lm} landmarks, {time.time()-t_run:.0f}s", flush=True)
