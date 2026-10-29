"""Incremental precision VIO — iSAM2, frame-at-a-time (deterministic, no windows).

Classical estimator topology: one frame at a time, explicit landmarks
(GenericProjectionFactor with per-camera body_P_sensor from the factory
extrinsic), full-rate CombinedImuFactors, gravity-aligned static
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
ap.add_argument("--extfix", action="store_true", help="July's baked 2.9-deg EXT_FIX; off by default: it reads the gyro along "
                "3-deg-wrong axes, so fast head turns tilt gravity into velocity and v4 runs away (R_09/R_11-13)")
ap.add_argument("--lag", type=float, default=0.0, help="fixed-lag smoother window (s); 0 = full iSAM2")
ap.add_argument("--ma_anchor", default="", help="old maslam trajectory: add its relative poses as robust-scaffold between-factors (hybrid mode)")
ap.add_argument("--reacq", action="store_true", help="ORB re-acquisition: merge revisit tracks into lost landmark ids (FIX 5)")
ap.add_argument("--kf_dt", type=float, default=0.0, help="keyframe mode: smoother runs on frames >= kf_dt s apart, landmarks expire with their birth keyframe, other frames IMU-densified; 0 = every frame")
ap.add_argument("--t0", type=float, default=0.0, help="crop: start s after the first frame (debug repro)")
ap.add_argument("--t1", type=float, default=0.0, help="crop: end s after the first frame; 0 = to the end")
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
    if a.t0 or a.t1:
        ss = [s_ for s_ in ss if s_[0] - ss[0][0] >= a.t0 and (not a.t1 or s_[0] - ss[0][0] <= a.t1)]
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
    if a.extfix:
        Rd = Rotation.from_rotvec(-EXT_FIX).as_matrix()
        T = np.block([[Rd @ T[:3, :3], (Rd @ T[:3, 3]).reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]])
    bps[cam] = gtsam.Pose3(gtsam.Rot3(T[:3, :3]), gtsam.Point3(*T[:3, 3]))

# ---- tracks: cam0 backbone only (cam1 enters via per-frame stereo matching) ----
t0 = time.time()
MERGED = set()
tracks = track_sequence(paths, min_len=a.min_track, reacq=a.reacq, merged_out=MERGED)   # BOTH cams as independent streams
# (cross-cam stereo measured at 0.1 matches/frame — 75.3 deg between optical axes;
#  the rig is NOT a usable appearance-stereo pair. Keep dual-mono coverage instead.)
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
    h1t, w1t = img1.shape[:2]              # true cam1 bounds (per-seq geometry varies)
    if img1.shape != img0.shape:
        Ht = max(img0.shape[0], img1.shape[0]); Wt = max(img0.shape[1], img1.shape[1])
        img0 = cv2.copyMakeBorder(img0, 0, Ht - img0.shape[0], 0, Wt - img0.shape[1], cv2.BORDER_CONSTANT, value=0)
        img1 = cv2.copyMakeBorder(img1, 0, Ht - img1.shape[0], 0, Wt - img1.shape[1], cv2.BORDER_CONSTANT, value=0)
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
    h1, w1 = h1t, w1t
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

# ---- keyframe mode: tracks stay full-rate, the smoother only sees keyframes ----
ts_all, kf = ts, list(range(n))
if a.kf_dt > 0:
    kf = [0]
    for fi in range(1, n):
        if ts[fi] - ts[kf[-1]] >= a.kf_dt - 1e-3:
            kf.append(fi)
    remap = {f: j for j, f in enumerate(kf)}
    obs_by_frame = {remap[f]: o for f, o in obs_by_frame.items() if f in remap}
    track_obs = {tid: [(remap[f], c_, u_, v_) for f, c_, u_, v_ in o if f in remap] for tid, o in track_obs.items()}
    stereo_obs = {(tid, remap[f]): uv for (tid, f), uv in stereo_obs.items() if f in remap}
    ts, n = ts[kf], len(kf)
    print(f"keyframe mode: {n} keyframes (every {a.kf_dt}s) from {len(ts_all)} frames", flush=True)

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
ip.setRelinearizeThreshold(0.1); ip.enablePartialRelinearizationCheck = True
ip.relinearizeSkip = 10
ip.setFactorization("CHOLESKY")   # Cholesky fails (Indeterminant) on the stiff IMU chain
if a.lag > 0:
    isam = None
    # gtsam 4.3 moved the fixed-lag smoother from gtsam_unstable into gtsam
    FLS = getattr(gtsam, "IncrementalFixedLagSmoother", None) or __import__("gtsam_unstable").IncrementalFixedLagSmoother
    flsm = FLS(a.lag, ip)
else:
    isam = gtsam.ISAM2(ip)
    flsm = None

_cur_vals = None
def upd(gg, vv, tmap=None):
    """update either smoother; tmap: {key: t} for lag mode"""
    global _cur_vals
    if flsm is not None:
        k = gtsam.FixedLagSmootherKeyTimestampMap()
        for kk, tt_ in (tmap or {}).items():
            k.insert((kk, tt_))
        flsm.update(gg, vv, k)
        _cur_vals = None
    else:
        isam.update(gg, vv)

def _vals():
    global _cur_vals
    if _cur_vals is None:
        _cur_vals = flsm.calculateEstimate()
    return _cur_vals

def est_pose(key):
    return _vals().atPose3(key) if flsm is not None else getattr(isam, "calculateEstimatePose3")(key)

def est_vec(key):
    return _vals().atVector(key) if flsm is not None else getattr(isam, "calculateEstimateVector")(key)

def est_point(key):
    return _vals().atPoint3(key) if flsm is not None else getattr(isam, "calculateEstimatePoint3")(key)

def est_bias(key):
    return (_vals() if flsm is not None else isam.calculateEstimate()).atConstantBias(key)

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
upd(g, vals, {X(0): ts[0], V(0): ts[0], B(0): ts[0]})

PX = gtsam.noiseModel.Robust.Create(
    gtsam.noiseModel.mEstimator.Huber.Create(1.5), gtsam.noiseModel.Isotropic.Sigma(2, 1.0))
active = {}             # tid -> True (landmark in graph)
dead = set()            # tid rejected forever
n_lm = 0

def cam_pose(fi_, cam_, est_pose):
    return est_pose.compose(bps[cam_])

def try_triangulate(tid):
    """Motion triangulation with PARALLAX-ANGLE conditioning gate (no position
    priors, no crude baseline gate): activate only when the observing rays span
    >= 1.0 deg — the proper determinacy condition."""
    global n_lm
    obs = track_obs[tid]
    seen = [(fi, cam, u_, v_) for fi, cam, u_, v_ in obs if fi <= i]
    # contiguous trailing stint only (reacq-merged tracks span death gaps)
    cut = 0
    for k in range(len(seen) - 1, 0, -1):
        if ts[seen[k][0]] - ts[seen[k - 1][0]] > 2.0:
            cut = k
            break
    seen = seen[cut:]
    if len(seen) < 5:
        rej["short"] += 1
        return None
    try:
        poses = gtsam.Pose3Vector()
        meas = gtsam.Point2Vector()
        cam0 = seen[0][1]
        for fi, cam, u_, v_ in seen[:: max(1, len(seen) // 8)]:
            if cam != cam0:
                continue
            poses.append(est_pose(X(fi)).compose(bps[cam]))
            meas.append(gtsam.Point2(u_, v_))
        if len(poses) < 3:
            rej["short"] += 1
            return None
        pt = gtsam.triangulatePoint3(poses, Ks[cam0], meas, 1e-9, True)
    except Exception:
        rej["exc"] += 1
        return None
    # parallax-angle conditioning gate over the full observation arc
    d_first = np.asarray(pt) - np.asarray(poses[0].translation())
    d_last = np.asarray(pt) - np.asarray(poses[len(poses) - 1].translation())
    cosang = d_first @ d_last / max(np.linalg.norm(d_first) * np.linalg.norm(d_last), 1e-12)
    if np.degrees(np.arccos(np.clip(cosang, -1, 1))) < 1.0:
        rej["parallax"] += 1
        return None
    for fi, cam, u_, v_ in seen:
        Tc = est_pose(X(fi)).compose(bps[cam])
        pc = Tc.transformTo(pt)
        if pc[2] < 0.3 or pc[2] > 25.0:
            rej["depth"] += 1
            dead.add(tid)
            return None
        try:
            pr = gtsam.PinholeCameraCal3_S2(Tc, Ks[cam]).project(pt)
        except Exception:
            dead.add(tid)
            return None
        if np.linalg.norm(np.asarray(pr) - np.array([u_, v_])) > 3.0:
            rej["reproj"] += 1
            dead.add(tid)
            return None
    gf = gtsam.NonlinearFactorGraph()
    vv = gtsam.Values()
    vv.insert(lm_key(tid), pt)
    # weak birth prior on EVERY landmark (sigma 2x depth = negligible info):
    # guards BOTH merged-landmark rank collapse AND lag-mode orphan landmarks
    # whose supporting poses marginalize out (l-variable indeterminacy on R_04+)
    d0_ = float(np.linalg.norm(np.asarray(pt) - np.asarray(
        est_pose(X(i)).translation())))
    gf.push_back(gtsam.PriorFactorPoint3(lm_key(tid), pt,
        gtsam.noiseModel.Isotropic.Sigma(3, max(2.0, 2.0 * d0_))))
    for fi, cam, u_, v_ in seen:
        gf.push_back(gtsam.GenericProjectionFactorCal3_S2(
            gtsam.Point2(u_, v_), PX, X(fi), lm_key(tid), Ks[cam], bps[cam]))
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

# ---- hybrid scaffold: MapAnything relative poses from an old maslam run ----
ma_pairs = {}
if a.ma_anchor:
    mtr = np.loadtxt(a.ma_anchor)
    mtt = mtr[:, 0].copy(); mtt = np.where(mtt > 1e7, mtt / 1e9, mtt)
    from scipy.spatial.transform import Rotation as _R
    idxs_m = np.clip(np.searchsorted(ts, mtt), 0, n - 1)
    prev_k = None
    for k in range(len(mtt)):
        fi_ = int(idxs_m[k])
        if abs(ts[fi_] - mtt[k]) > 0.06:
            continue
        if prev_k is not None and fi_ > ma_pairs.get("last", -1):
            ka, kb = prev_k, k
            Ta = np.eye(4); Ta[:3, :3] = _R.from_quat(mtr[ka, 4:8]).as_matrix(); Ta[:3, 3] = mtr[ka, 1:4]
            Tb = np.eye(4); Tb[:3, :3] = _R.from_quat(mtr[kb, 4:8]).as_matrix(); Tb[:3, 3] = mtr[kb, 1:4]
            rel = np.linalg.inv(Ta) @ Tb
            ma_pairs[fi_] = (int(idxs_m[ka]), rel)
            ma_pairs["last"] = fi_
        prev_k = k
    ma_pairs.pop("last", None)
    print(f"hybrid scaffold: {len(ma_pairs)} MapAnything between-factors from {a.ma_anchor}", flush=True)
MA_SCAFF = gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.deg2rad(8.0) * np.ones(3), 0.25 * np.ones(3)])

t_run = time.time()
bias_est = b0
diag_rows = []
frame_diag = []   # t, |v|, vision factors, active seen, newborn, tracks in frame, active total, static, rejections
REJ = ("short", "exc", "parallax", "depth", "reproj")
rej = dict.fromkeys(REJ, 0)
sol_out = {}
pending = [0]
lm_last_ts = {}
lm_birth = {}
lm_gen = {}
kf_state = {}   # keyframe index -> (velocity, bias) for densification
def lm_key(tid):
    return L(tid * 4 + lm_gen.get(tid, 0))
for i in range(1, n):
    pim = imu.preintegrate(ts[i - 1], ts[i], bias_est)
    prev_pose = est_pose(X(i - 1))
    prev_vel = np.asarray(est_vec(V(i - 1)))
    nav = pim.predict(gtsam.NavState(prev_pose, prev_vel), bias_est)
    g = gtsam.NonlinearFactorGraph()
    vals = gtsam.Values()
    g.push_back(gtsam.CombinedImuFactor(X(i - 1), V(i - 1), X(i), V(i), B(i - 1), B(i), pim))
    # FIX 3: no per-frame feather bias (it let bias absorb real motion).
    # Keep a regularizer ONLY during the first 20 vision-less frames.
    if ts[i] - ts[0] < 0.999:   # first 20 frames at 20 Hz (time-based so keyframe mode matches)
        g.push_back(gtsam.PriorFactorConstantBias(B(i), b0,
            gtsam.noiseModel.Diagonal.Sigmas(np.r_[1.0 * np.ones(3), 0.1 * np.ones(3)])))
    if i in ma_pairs:
        ia_, rel_ = ma_pairs[i]
        if ia_ < i and (a.lag == 0 or ts[i] - ts[ia_] < a.lag - 1.0):
            g.push_back(gtsam.BetweenFactorPose3(X(ia_), X(i),
                gtsam.Pose3(gtsam.Rot3(rel_[:3, :3]), gtsam.Point3(*rel_[:3, 3])), MA_SCAFF))
    if is_static[i]:
        g.push_back(gtsam.PriorFactorVector(V(i), np.zeros(3), ZUPT))
    vals.insert(X(i), nav.pose())
    vals.insert(V(i), nav.velocity())
    vals.insert(B(i), bias_est)
    upd(g, vals, {X(i): ts[i], V(i): ts[i], B(i): ts[i]})

    # vision: attach observations of active landmarks; try to activate candidates
    gf_all = gtsam.NonlinearFactorGraph()
    vv_all = gtsam.Values()
    touched = set()
    n_act = 0
    n_seen_active = sum(1 for tid, _, _, _ in obs_by_frame.get(i, []) if tid in active)
    for tid, cam, u_, v_ in obs_by_frame.get(i, []):
        if tid in dead:
            continue
        if tid in active:
            # keyframe mode ages landmarks from birth (they are stamped with it), so a landmark
            # is marginalized with its host keyframes instead of densely linking the window
            lm_ref = lm_birth if a.kf_dt > 0 else lm_last_ts
            if a.lag > 0 and ts[i] - lm_ref.get(tid, ts[i]) > a.lag - 0.5:
                del active[tid]              # marginalized out: retire, allow re-birth
                if a.kf_dt > 0:
                    lm_gen[tid] = (lm_gen.get(tid, 0) + 1) % 4   # old key long marginalized by reuse
                elif lm_gen.get(tid, 0) < 3:
                    lm_gen[tid] = lm_gen.get(tid, 0) + 1
                else:
                    dead.add(tid)
                continue
            try:
                pt = est_point(lm_key(tid))
                Tc = est_pose(X(i)).compose(bps[cam])
                pr = gtsam.PinholeCameraCal3_S2(Tc, Ks[cam]).project(pt)
                if np.linalg.norm(np.asarray(pr) - np.array([u_, v_])) > 8.0:
                    continue
            except Exception:
                continue
            gf_all.push_back(gtsam.GenericProjectionFactorCal3_S2(
                gtsam.Point2(u_, v_), PX, X(i), lm_key(tid), Ks[cam], bps[cam]))
            touched.add(tid)
            # FIX 1b: continuous stereo — attach the cam1 measurement too
            if (tid, i) in stereo_obs:
                u1_, v1_ = stereo_obs[(tid, i)]
                try:
                    Tc1_ = est_pose(X(i)).compose(bps[1])
                    pr1 = gtsam.PinholeCameraCal3_S2(Tc1_, Ks[1]).project(pt)
                    if np.linalg.norm(np.asarray(pr1) - np.array([u1_, v1_])) <= 8.0:
                        gf_all.push_back(gtsam.GenericProjectionFactorCal3_S2(
                            gtsam.Point2(u1_, v1_), PX, X(i), lm_key(tid), Ks[1], bps[1]))
                except Exception:
                    pass
        elif n_act < 40 and n_seen_active + n_act < 120:   # relaxed budget (stereo conditions cheaply)
            r = try_triangulate(tid)
            if r is not None:
                n_act += 1
                touched.add(tid)
                gf, vv = r
                for k in range(gf.size()):
                    gf_all.push_back(gf.at(k))
                vv_all.insert(vv)
    if gf_all.size() < 3:
        # vision-starved frame: numerical stabilizer anchored at CURRENT bias
        # (not zero -> no pull-to-zero distortion), prevents ill-posed windows
        gs = gtsam.NonlinearFactorGraph()
        gs.push_back(gtsam.PriorFactorConstantBias(B(i), bias_est,
            gtsam.noiseModel.Diagonal.Sigmas(np.r_[0.5 * np.ones(3), 0.05 * np.ones(3)])))
        try:
            upd(gs, gtsam.Values(), {})
        except Exception:
            pass
    if gf_all.size():
        try:
            if a.kf_dt > 0:   # stamp only newborns; existing landmarks keep their birth time
                born = [t_ for t_ in touched if vv_all.exists(lm_key(t_))]
                upd(gf_all, vv_all, {lm_key(t_): ts[i] for t_ in born})
                for t_ in born:
                    lm_birth[t_] = ts[i]
            else:
                upd(gf_all, vv_all, {lm_key(t_): ts[i] for t_ in touched})
            for t_ in touched:
                lm_last_ts[t_] = ts[i]
        except Exception as e:
            print(f"  [warn] vision update failed at frame {i}: {str(e)[:60]}", flush=True)
    # harvest poses about to leave the lag window (near-fully smoothed)
    if a.lag > 0:
        pending.append(i)
        while pending and ts[pending[0]] < ts[i] - a.lag + 0.6:
            j = pending.pop(0)
            try:
                sol_out[j] = est_pose(X(j))
                if a.kf_dt > 0:
                    kf_state[j] = (np.asarray(est_vec(V(j))), est_bias(B(j)))
            except Exception:
                pass
    frame_diag.append([ts[i], np.linalg.norm(np.asarray(est_vec(V(i)))), gf_all.size(), n_seen_active, n_act,
                       len(obs_by_frame.get(i, [])), len(active), float(is_static[i])] + [rej[k] for k in REJ])
    rej = dict.fromkeys(REJ, 0)
    if i % 50 == 0:   # bias getter not wrapped; refresh via full estimate periodically
        bias_est = est_bias(B(i))
    if i % 50 == 0:   # sidecar for the bias-vs-|omega| discriminator (fix 7 diagnostic)
        m_ = (_it >= ts[i] - 0.25) & (_it <= ts[i] + 0.25)
        w_ = float(_gy[m_].mean()) if m_.sum() else 0.0
        diag_rows.append([ts[i], w_] + np.asarray(bias_est.accelerometer()).tolist())
    if i % 200 == 0:
        ba = np.linalg.norm(np.asarray(bias_est.accelerometer()))
        print(f"  frame {i}/{n} lm={n_lm} acc_b={ba:.3f} ({time.time()-t_run:.0f}s)", flush=True)

if a.lag > 0:
    for j in pending:
        try:
            sol_out[j] = est_pose(X(j))
            if a.kf_dt > 0:
                kf_state[j] = (np.asarray(est_vec(V(j))), est_bias(B(j)))
        except Exception:
            pass
    get_pose = lambda i_: sol_out.get(i_)
else:
    est = isam.calculateEstimate()
    get_pose = lambda i_: est.atPose3(X(i_))
if a.kf_dt > 0:
    # densify: every original frame = IMU prediction from its preceding smoothed keyframe
    dense = {}
    for j, f0 in enumerate(kf):
        if j not in sol_out or j not in kf_state:
            continue
        vel_, bias_ = kf_state[j]
        nav0 = gtsam.NavState(sol_out[j], vel_)
        dense[f0] = sol_out[j]
        for f in range(f0 + 1, kf[j + 1] if j + 1 < len(kf) else len(ts_all)):
            dense[f] = imu.preintegrate(ts[j], ts_all[f], bias_).predict(nav0, bias_).pose()
    get_pose, ts, n = dense.get, ts_all, len(ts_all)
with open(a.out, "w") as fo:
    for i in range(n):
        P = get_pose(i)
        if P is None:
            continue
        q = Rotation.from_matrix(P.rotation().matrix()).as_quat()
        t_ = np.asarray(P.translation())
        fo.write(f"{int(ts[i]*1e9)} {t_[0]:.6f} {t_[1]:.6f} {t_[2]:.6f} "
                 f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
np.savetxt(a.out + ".biasdiag", np.array(diag_rows))
np.savetxt(a.out + ".framediag", np.array(frame_diag), fmt="%.4f")
print(f"VIOISAM_DONE {n} frames, {n_lm} landmarks, {time.time()-t_run:.0f}s", flush=True)
