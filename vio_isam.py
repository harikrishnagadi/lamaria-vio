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

# ---- tracks: cam0 backbone only (cam1 enters via per-frame stereo matching) ----
t0 = time.time()
tracks = track_sequence({0: paths[0]}, min_len=a.min_track)
obs_by_frame = {}
track_obs = {}          # tid -> list[(fi, cam, u, v)] in frame order
for tid, (cam, obs) in tracks.items():
    for fi, u, v in obs:
        obs_by_frame.setdefault(fi, []).append((tid, cam, u, v))
        track_obs.setdefault(tid, []).append((fi, cam, u, v))
print(f"{n} frames, {len(tracks)} cam0 tracks in {time.time()-t0:.0f}s", flush=True)

# ---- FIX 1: stereo pre-pass — cross-LK cam0->cam1 at every synced frame ----
# The rig is a metric depth sensor every 50 ms; epipolar-gate with the factory
# relative extrinsic (EXT_FIX is body-side, cancels in the relative transform).
import cv2

c0 = yaml.safe_load(open(f"{base}/calib_cam0.yaml"))
c1 = yaml.safe_load(open(f"{base}/calib_cam1.yaml"))
T0 = np.array(c0["Tic"], dtype=np.float64)   # imu<-cam
T1 = np.array(c1["Tic"], dtype=np.float64)
T_c1_c0 = np.linalg.inv(T1) @ T0             # cam1 <- cam0
R10, t10 = T_c1_c0[:3, :3], T_c1_c0[:3, 3]
rot_ang_10 = np.degrees(np.arccos(np.clip((np.trace(R10) - 1) / 2, -1, 1)))
print(f"stereo baseline |t| = {np.linalg.norm(t10):.3f} m, relative rot {rot_ang_10:.1f} deg", flush=True)
Ex = np.array([[0, -t10[2], t10[1]], [t10[2], 0, -t10[0]], [-t10[1], t10[0], 0]]) @ R10
K0m = np.array([[c0["calibration"][0], 0, c0["calibration"][2]],
                [0, c0["calibration"][1], c0["calibration"][3]], [0, 0, 1.0]])
K1m = np.array([[c1["calibration"][0], 0, c1["calibration"][2]],
                [0, c1["calibration"][1], c1["calibration"][3]], [0, 0, 1.0]])
Fm = np.linalg.inv(K1m).T @ Ex @ np.linalg.inv(K0m)

pts_by_frame = {}
for tid, (cam, obs) in tracks.items():
    for fi, u, v in obs:
        pts_by_frame.setdefault(fi, []).append((tid, u, v))

LKS = dict(winSize=(21, 21), maxLevel=3,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
stereo_obs = {}          # (tid, fi) -> (u1, v1)
t0 = time.time()
for fi in range(n):
    pl = pts_by_frame.get(fi)
    if not pl:
        continue
    img0 = cv2.imread(paths[0][fi], cv2.IMREAD_GRAYSCALE)
    img1 = cv2.imread(paths[1][fi], cv2.IMREAD_GRAYSCALE)
    if img1.shape != img0.shape:   # cam1 rectified to 757x569 vs cam0 758x572
        img1 = cv2.copyMakeBorder(img1, 0, img0.shape[0] - img1.shape[0],
                                  0, img0.shape[1] - img1.shape[1], cv2.BORDER_CONSTANT, value=0)
    p0 = np.array([[u, v] for _, u, v in pl], np.float32).reshape(-1, 1, 2)
    # init cross-LK through the infinite homography (pre-warp the large inter-cam rotation)
    Hinf = K1m @ R10 @ np.linalg.inv(K0m)
    ph = (Hinf @ np.hstack([p0.reshape(-1, 2), np.ones((len(pl), 1))]).T).T
    p1_init = (ph[:, :2] / ph[:, 2:3]).astype(np.float32).reshape(-1, 1, 2)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(img0, img1, p0, p1_init.copy(),
                                         flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LKS)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(img1, img0, p1, None, **LKS)
    fb = np.linalg.norm(p0b.reshape(-1, 2) - p0.reshape(-1, 2), axis=1)
    p1 = p1.reshape(-1, 2)
    h1, w1 = 569, 757   # true cam1 bounds (pre-padding)
    for k, (tid, u, v) in enumerate(pl):
        if st[k] != 1 or st2[k] != 1 or fb[k] > 0.8:
            continue
        u1, v1 = float(p1[k, 0]), float(p1[k, 1])
        if not (4 < u1 < w1 - 4 and 4 < v1 < h1 - 4):
            continue
        l_ = Fm @ np.array([u, v, 1.0])
        d_ = abs(l_ @ np.array([u1, v1, 1.0])) / max(np.hypot(l_[0], l_[1]), 1e-9)
        if d_ < 2.0:
            stereo_obs[(tid, fi)] = (u1, v1)
    if fi % 300 == 0:
        print(f"  [stereo] frame {fi}/{n} pairs={len(stereo_obs)} ({time.time()-t0:.0f}s)", flush=True)
print(f"stereo pairs: {len(stereo_obs)} in {time.time()-t0:.0f}s", flush=True)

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
    """FIX 1: STEREO BIRTH — instant metric triangulation from the rig at frame i.
    No motion baseline, no 0.4s wait, no position prior (FIX 4): the fixed
    inter-camera baseline conditions the landmark by itself."""
    global n_lm
    if (tid, i) not in stereo_obs:
        return None
    obs = track_obs[tid]
    seen = [(fi, cam, u_, v_) for fi, cam, u_, v_ in obs if fi <= i]
    if len(seen) < 2:
        return None
    u0, v0 = seen[-1][2], seen[-1][3]
    u1, v1 = stereo_obs[(tid, i)]
    Xi = isam.calculateEstimatePose3(X(i))
    Tc0, Tc1 = Xi.compose(bps[0]), Xi.compose(bps[1])
    try:
        poses = gtsam.Pose3Vector([Tc0, Tc1])
        # NOTE: two-view triangulation across DIFFERENT intrinsics — use cam0 K
        # for both is wrong; use CameraSetCal3_S2 path via manual DLT instead:
        r0 = np.linalg.inv(K0m) @ np.array([u0, v0, 1.0])
        r1 = np.linalg.inv(K1m) @ np.array([u1, v1, 1.0])
        M0, M1 = Tc0.matrix(), Tc1.matrix()
        A = np.zeros((4, 4))
        A[0] = r0[0] * M0inv(M0)[2] - M0inv(M0)[0]
        A[1] = r0[1] * M0inv(M0)[2] - M0inv(M0)[1]
        A[2] = r1[0] * M0inv(M1)[2] - M0inv(M1)[0]
        A[3] = r1[1] * M0inv(M1)[2] - M0inv(M1)[1]
        _, _, Vt = np.linalg.svd(A)
        ph = Vt[-1]
        if abs(ph[3]) < 1e-12:
            return None
        pt = gtsam.Point3(*(ph[:3] / ph[3]))
    except Exception:
        return None
    # conditioning gate: parallax angle between the two rays >= 0.8 deg
    d0 = np.asarray(pt) - np.asarray(Tc0.translation())
    d1 = np.asarray(pt) - np.asarray(Tc1.translation())
    cosang = d0 @ d1 / max(np.linalg.norm(d0) * np.linalg.norm(d1), 1e-12)
    if np.degrees(np.arccos(np.clip(cosang, -1, 1))) < 0.8:
        return None
    # depth + reprojection validation on both views and buffered cam0 history
    checks = [(i, 0, u0, v0), (i, 1, u1, v1)] + [(fi, cam, u_, v_) for fi, cam, u_, v_ in seen[:-1]]
    for fi, cam, u_, v_ in checks:
        Tc = isam.calculateEstimatePose3(X(fi)).compose(bps[cam])
        pc = Tc.transformTo(pt)
        if pc[2] < 0.3 or pc[2] > 25.0:
            dead.add(tid)
            return None
        try:
            pr = gtsam.PinholeCameraCal3_S2(Tc, Ks[cam]).project(pt)
        except Exception:
            dead.add(tid)
            return None
        if np.linalg.norm(np.asarray(pr) - np.array([u_, v_])) > 3.0:
            dead.add(tid)
            return None
    gf = gtsam.NonlinearFactorGraph()
    vv = gtsam.Values()
    vv.insert(L(tid), pt)
    for fi, cam, u_, v_ in checks:
        gf.push_back(gtsam.GenericProjectionFactorCal3_S2(
            gtsam.Point2(u_, v_), PX, X(fi), L(tid), Ks[cam], bps[cam]))
    active[tid] = True
    n_lm += 1
    return gf, vv

def M0inv(M):
    """inverse of a camera pose matrix (world_T_cam) -> projection rows (cam_T_world)."""
    Mi = np.eye(4)
    Mi[:3, :3] = M[:3, :3].T
    Mi[:3, 3] = -M[:3, :3].T @ M[:3, 3]
    return Mi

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
diag_rows = []
for i in range(1, n):
    pim = imu.preintegrate(ts[i - 1], ts[i], bias_est)
    prev_pose = isam.calculateEstimatePose3(X(i - 1))
    prev_vel = np.asarray(isam.calculateEstimateVector(V(i - 1)))
    nav = pim.predict(gtsam.NavState(prev_pose, prev_vel), bias_est)
    g = gtsam.NonlinearFactorGraph()
    vals = gtsam.Values()
    g.push_back(gtsam.CombinedImuFactor(X(i - 1), V(i - 1), X(i), V(i), B(i - 1), B(i), pim))
    # FIX 3: no per-frame feather bias (it let bias absorb real motion).
    # Keep a regularizer ONLY during the first 20 vision-less frames.
    if i < 20:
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
            # FIX 1b: continuous stereo — attach the cam1 measurement too
            if (tid, i) in stereo_obs:
                u1_, v1_ = stereo_obs[(tid, i)]
                try:
                    Tc1_ = isam.calculateEstimatePose3(X(i)).compose(bps[1])
                    pr1 = gtsam.PinholeCameraCal3_S2(Tc1_, Ks[1]).project(pt)
                    if np.linalg.norm(np.asarray(pr1) - np.array([u1_, v1_])) <= 8.0:
                        gf_all.push_back(gtsam.GenericProjectionFactorCal3_S2(
                            gtsam.Point2(u1_, v1_), PX, X(i), L(tid), Ks[1], bps[1]))
                except Exception:
                    pass
        elif n_act < 40 and n_seen_active + n_act < 120:   # relaxed budget (stereo conditions cheaply)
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
    if i % 50 == 0:   # sidecar for the bias-vs-|omega| discriminator (fix 7 diagnostic)
        m_ = (_it >= ts[i] - 0.25) & (_it <= ts[i] + 0.25)
        w_ = float(_gy[m_].mean()) if m_.sum() else 0.0
        diag_rows.append([ts[i], w_] + np.asarray(bias_est.accelerometer()).tolist())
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
np.savetxt(a.out + ".biasdiag", np.array(diag_rows))
print(f"VIOISAM_DONE {n} frames, {n_lm} landmarks, {time.time()-t_run:.0f}s", flush=True)
