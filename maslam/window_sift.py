"""window_ba.py with SIFT on the keyframe images instead of the loop closer's ORB (visloc-rs uses SIFT at 2 Hz).

Online visual-inertial windows over v4's keyframes: settle the slowly wandering gyro bias that the 4 s smoother cannot.

After the factory IMU model, the gyro bias still wanders by ~2-4e-3 rad/s over minutes; inside v4's 4 s window that is a
fraction of a degree, invisible, so the heading drifts (R_12: ~27 deg over 17 min). visloc-rs's answer, reproduced here:
every `--every` s, solve the last `--span` s of 2 Hz keyframes with IMU factors between them and ORB features matched
across the whole window (up to 128 s apart, verified by an essential matrix so the drifting odometry cannot pick them).
Each window sees no later data and starts from the previous one; its first keyframe is held at the previous estimate.
Input: the loop-closure keyframe database (`<run>.txt.loopdb.pkl`) and the per-frame odometry (`<run>.txt.odo`).
usage: python window_ba.py <run>.txt R_12_10cp --imu_rect --calib calib_devA_rect.npy --out out.txt
"""
import argparse
import pickle
import time

import cv2
import gtsam
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot
from gtsam.symbol_shorthand import B, L, V, X

from imu import DEFAULT_NOISE, IMUHandler

ap = argparse.ArgumentParser()
ap.add_argument("run", help="v4 output .txt with .loopdb.pkl and .odo beside it")
ap.add_argument("seq")
ap.add_argument("--out", required=True)
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
ap.add_argument("--imu_rect", action="store_true")
ap.add_argument("--calib")
ap.add_argument("--span", type=float, default=240.0)
ap.add_argument("--every", type=float, default=30.0)
ap.add_argument("--offsets", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256], help="keyframe gaps matched")
ap.add_argument("--iters", type=int, default=15)
ap.add_argument("--odo_sigma", type=float, nargs=2, default=None, metavar=("ROT", "TRANS"),
                help="v4 relative motion between consecutive keyframes as a soft factor (rad, m per 0.5 s step)")
ap.add_argument("--tri_px", type=float, default=4.0, help="triangulation gate: max reprojection error with the current poses")
ap.add_argument("--px", type=float, default=1.0, help="pixel noise of a keypoint")
ap.add_argument("--warmup", type=float, default=0.0, help="seconds after the start with a 10x looser gyro bias random walk (device warming up)")
ap.add_argument("--loop_rot_sigma", type=float, default=None, help="--loops: loop rotation sigma (rad); loose = translation only")
ap.add_argument("--loops", action="store_true", help="close v4's stored loops (loopdb) over the window trajectory with LoopCloser's pose graph")
ap.add_argument("--contrast", type=float, default=0.04, help="SIFT contrast threshold (OpenCV default 0.04; lower = more features)")
ap.add_argument("--min_obs", type=int, default=3, help="shortest track kept (views)")
ap.add_argument("--sift_n", type=int, default=1500, help="SIFT features per keyframe image")
ap.add_argument("--max_lm", type=int, default=150, help="new landmarks per keyframe (subsampled tracks)")
a = ap.parse_args()

db = pickle.load(open(a.run + ".loopdb.pkl", "rb"))
kfs = db["kfs"]
n = len(kfs)
base = f"{a.data_root}/{a.seq}"
cal = np.load(a.calib) if a.calib else np.zeros(7)
Ks, Tbc = {}, {}
for c in (0, 1):
    y = yaml.safe_load(open(f"{base}/calib_cam{c}.yaml"))
    fx, fy, cx, cy = y["calibration"][:4]
    Ks[c] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    T = np.array(y["Tic"], float)
    Rd = cv2.Rodrigues(np.deg2rad(cal[1 + 3 * c: 4 + 3 * c]))[0]
    Tbc[c] = np.block([[Rd @ T[:3, :3], (Rd @ T[:3, 3])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
imu = IMUHandler(f"{base}/imu_rect.txt" if a.imu_rect else f"{base}/imu.txt", noise=DEFAULT_NOISE)
imu.t = imu.t - cal[0] * 1e-3
# shortcut: a step from 10x to 1x at --warmup s, not visloc-rs's decay; upgrade if warm-up helps on the dev walks
imu_warm = IMUHandler(f"{base}/imu_rect.txt" if a.imu_rect else f"{base}/imu.txt", noise=DEFAULT_NOISE[:3] + (10 * DEFAULT_NOISE[3],))
imu_warm.t = imu.t
inv = np.linalg.inv

# ---- SIFT on each keyframe's two images (cached next to the run) ----
fcache = a.run + f".sift{a.sift_n}c{a.contrast}.pkl"
try:
    feats = pickle.load(open(fcache, "rb"))
except FileNotFoundError:
    t0 = time.time()
    sift = cv2.SIFT_create(a.sift_n, contrastThreshold=a.contrast)
    names = {c: np.loadtxt(f"{base}/camstamp_cam{c}.txt", dtype=str)[10:] for c in (0, 1)}   # v4's frame list (it skips the first 10)
    feats = []
    for k in kfs:
        f = {}
        for c in (0, 1):
            assert abs(float(names[c][k["i"], 0]) - k["t"]) < 0.02, "keyframe index does not match the image list"
            kp, d = sift.detectAndCompute(cv2.imread(f"{base}/{a.seq}/aria/cam{c}/data/{names[c][k['i'], 1]}", cv2.IMREAD_GRAYSCALE), None)
            f[c] = dict(qpts=np.float32([p.pt for p in kp]), qdesc=d if d is not None else np.zeros((0, 128), np.float32))
        feats.append(f)
    from sift_u8 import conv; pickle.dump(conv(feats), open(fcache, "wb"))   # as window_ba
    print(f"SIFT: {np.mean([len(f[0]['qpts']) for f in feats]):.0f} per image, {time.time() - t0:.0f}s", flush=True)
for k, f in zip(kfs, feats):
    k["v"] = f

# ---- matches across keyframes, verified by an essential matrix (independent of the odometry) ----
t0 = time.time()
bf = cv2.BFMatcher(cv2.NORM_L2)
parent = {}


def find(x):
    while parent.get(x, x) != x:
        parent[x] = parent.get(parent[x], parent[x])
        x = parent[x]
    return x


def union(p, q):
    rp, rq = find(p), find(q)
    if rp != rq:
        parent[max(rp, rq)] = min(rp, rq)


cache = a.run + f".sift{a.sift_n}c{a.contrast}m{a.min_obs}tracks{'_'.join(map(str, a.offsets))}.pkl"   # matching depends only on the run and the offsets
try:
    tracks, n_pairs = pickle.load(open(cache, "rb"))
except FileNotFoundError:
    n_pairs = 0
    for j in range(n):
        for d in a.offsets:
            i = j - d
            if i < 0:
                break
            for c in (0, 1):
                vi, vj = kfs[i]["v"].get(c), kfs[j]["v"].get(c)
                if vi is None or vj is None or len(vi["qdesc"]) < 20 or len(vj["qdesc"]) < 20:
                    continue
                good = [m for m, m2 in (p for p in bf.knnMatch(vj["qdesc"], vi["qdesc"], k=2) if len(p) == 2)
                        if m.distance < 0.8 * m2.distance]
                if len(good) < 15:
                    continue
                pj = np.float64([vj["qpts"][m.queryIdx] for m in good]); pi = np.float64([vi["qpts"][m.trainIdx] for m in good])
                E, inl = cv2.findEssentialMat(pi, pj, Ks[c], cv2.RANSAC, 0.999, 1.0)
                if E is None or inl is None or inl.sum() < 15:
                    continue
                for m, ok in zip(good, inl.ravel()):
                    if ok:
                        union((i, c, m.trainIdx), (j, c, m.queryIdx))
                n_pairs += 1
    tracks = {}
    for node in list(parent):
        tracks.setdefault(find(node), []).append(node)
    tracks = [sorted(v) for v in tracks.values() if len(v) >= a.min_obs and len({(k, c) for k, c, _ in v}) == len(v)]   # no kf seen twice
    pickle.dump((tracks, n_pairs), open(cache, "wb"))
by_kf = {}
for ti, tr in enumerate(tracks):
    by_kf.setdefault(tr[0][0], []).append(ti)
rng = np.random.default_rng(0)
keep = set()
for k, ts_ in by_kf.items():   # cap new landmarks per keyframe, preferring long tracks
    ts_ = sorted(ts_, key=lambda ti: -len(tracks[ti]))
    keep.update(ts_[:a.max_lm])
print(f"matching: {n_pairs} verified pairs, {len(tracks)} tracks, {len(keep)} kept, {time.time() - t0:.0f}s", flush=True)

# ---- windows ----
NOISE_PX = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345), gtsam.noiseModel.Isotropic.Sigma(2, a.px))
gK = {c: gtsam.Cal3_S2(Ks[c][0, 0], Ks[c][1, 1], 0.0, Ks[c][0, 2], Ks[c][1, 2]) for c in (0, 1)}
gB = {c: gtsam.Pose3(Tbc[c]) for c in (0, 1)}
kt = np.array([k["t"] for k in kfs])
odo = {k: kfs[k]["T"] for k in range(n)}
est_T = {}                     # latest estimate per keyframe
est_v, est_b = {}, {}
first_T = {}                   # estimate from the first window that solved it (<= `every` s after the keyframe)


def init_from(k_ref, k):
    """Odometry of k carried on the reference keyframe's correction."""
    return est_T[k_ref] @ inv(odo[k_ref]) @ odo[k]


def triangulate(obs, T):
    A = []
    for k, c, f in obs:
        Tcw = inv(T[k] @ Tbc[c]); P = Ks[c] @ Tcw[:3]
        u, v = kfs[k]["v"][c]["qpts"][f]
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    _, _, Vt = np.linalg.svd(np.array(A)); Xh = Vt[-1]
    if abs(Xh[3]) < 1e-9:
        return None
    Xw = Xh[:3] / Xh[3]
    for k, c, f in obs:                       # in front of every camera and reprojecting within tri_px
        Tcw = inv(T[k] @ Tbc[c]); pc = Tcw[:3, :3] @ Xw + Tcw[:3, 3]
        if pc[2] < 0.3 or pc[2] > 150:
            return None
        uv = (Ks[c] @ pc)[:2] / pc[2]
        if np.linalg.norm(uv - kfs[k]["v"][c]["qpts"][f]) > a.tri_px:
            return None
    return Xw


t_run = time.time()
w_end = kt[0] + a.every
n_win = 0
while True:
    last = int(np.searchsorted(kt, w_end, side="right")) - 1
    first = int(np.searchsorted(kt, w_end - a.span))
    ks = list(range(first, last + 1))
    # initial values: solved keyframes keep their estimate, new ones ride on the newest solved one
    solved = [k for k in ks if k in est_T]
    for k in ks:
        if k not in est_T:
            ref = max([s for s in solved if s < k], default=None)
            if ref is None:
                est_T[k] = odo[k]
                est_v[k] = np.zeros(3) if k == 0 else (odo[k][:3, 3] - odo[k - 1][:3, 3]) / max(kt[k] - kt[k - 1], 1e-3)
                est_b[k] = gtsam.imuBias.ConstantBias()
            else:
                est_T[k] = init_from(ref, k)
                Rc = est_T[ref][:3, :3] @ odo[ref][:3, :3].T
                est_v[k] = Rc @ ((odo[k][:3, 3] - odo[k - 1][:3, 3]) / max(kt[k] - kt[k - 1], 1e-3))
                est_b[k] = est_b[ref]
            solved.append(k)
    g, vals = gtsam.NonlinearFactorGraph(), gtsam.Values()
    k0 = ks[0]
    g.add(gtsam.PriorFactorPose3(X(k0), gtsam.Pose3(est_T[k0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
    g.add(gtsam.PriorFactorVector(V(k0), est_v[k0], gtsam.noiseModel.Isotropic.Sigma(3, 0.1)))
    g.add(gtsam.PriorFactorConstantBias(B(k0), est_b[k0],
                                        gtsam.noiseModel.Diagonal.Sigmas(np.r_[0.05 * np.ones(3), 0.005 * np.ones(3)])))
    for k in ks:
        vals.insert(X(k), gtsam.Pose3(est_T[k])); vals.insert(V(k), est_v[k]); vals.insert(B(k), est_b[k])
        if k > k0:
            pim = (imu_warm if kt[k] - kt[0] < a.warmup else imu).preintegrate(kt[k - 1], kt[k], est_b[k - 1])
            g.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim))
            if a.odo_sigma:   # v4's dense short-term tracking: local shape and scale; loose in rotation so its drift can be undone
                g.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), gtsam.Pose3(inv(odo[k - 1]) @ odo[k]),
                                               gtsam.noiseModel.Diagonal.Sigmas(np.r_[a.odo_sigma[0] * np.ones(3), a.odo_sigma[1] * np.ones(3)])))
    kset = set(ks)
    n_lm = 0
    for ti in keep:
        obs = [o for o in tracks[ti] if o[0] in kset]
        if len(obs) < a.min_obs:
            continue
        Xw = triangulate(obs, est_T)
        if Xw is None:
            continue
        for k, c, f in obs:
            g.add(gtsam.GenericProjectionFactorCal3_S2(gtsam.Point2(*kfs[k]["v"][c]["qpts"][f]), NOISE_PX,
                                                       X(k), L(ti), gK[c], gB[c]))
        vals.insert(L(ti), gtsam.Point3(*Xw))
        n_lm += 1
    p = gtsam.LevenbergMarquardtParams(); p.setMaxIterations(a.iters)
    try:
        r = gtsam.LevenbergMarquardtOptimizer(g, vals, p).optimize()
        for k in ks:
            est_T[k] = r.atPose3(X(k)).matrix(); est_v[k] = r.atVector(V(k)); est_b[k] = r.atConstantBias(B(k))
            first_T.setdefault(k, est_T[k])
    except RuntimeError as e:
        print(f"  window at {w_end - kt[0]:.0f}s failed: {e}", flush=True)
        for k in ks:
            first_T.setdefault(k, est_T[k])
    n_win += 1
    bg, ba = np.asarray(est_b[last].gyroscope()), np.asarray(est_b[last].accelerometer())
    print(f"window {n_win} t={w_end - kt[0]:.0f}s kfs {len(ks)} lm {n_lm} gyro bias {np.round(bg * 1e4, 1)}e-4 accel bias {np.round(ba, 3)} "
          f"({time.time() - t_run:.0f}s)", flush=True)
    if last >= n - 1:
        break
    w_end += a.every

# ---- per-frame output, each frame riding on its keyframe ----
odo_f = np.loadtxt(a.run + ".odo")
kf_frames = np.array([k["i"] for k in kfs])
outs = [("", est_T), (".first", first_T)]
if a.loops and db["loops"]:   # revisits further apart than one window: a pose graph over the window trajectory
    from loop_closure import LoopCloser
    for name, E in list(outs):
        lc = LoopCloser(db["Ks"], db["T_bcs"])
        lc.kfs, lc.loops = [dict(i=k["i"], t=k["t"], T=E[j]) for j, k in enumerate(kfs)], list(db["loops"])
        outs.append((name + ".loop", lc.optimise()))
        print(f"loops{name}: {len(lc.loops)} kept of {len(db['loops'])}", flush=True)
for name, E in outs:
    rows = []
    for fi, row in enumerate(odo_f):
        Tq = np.eye(4)
        Tq[:3, :3] = Rot.from_quat(row[4:8]).as_matrix(); Tq[:3, 3] = row[1:4]
        k = max(int(np.searchsorted(kf_frames, fi, side="right")) - 1, 0)
        Tc = E[k] @ inv(odo[k]) @ Tq
        rows.append([row[0], *Tc[:3, 3], *Rot.from_matrix(Tc[:3, :3]).as_quat()])
    np.savetxt(a.out + name, np.array(rows), fmt="%.0f" + " %.6f" * 3 + " %.9f" * 4)
    # heading only: v4's own steps, turned by the window's yaw correction about gravity, then re-integrated. The windows
    # settle the gyro bias (heading) but their scale is worse than v4's on R_11/R_12, so this keeps v4's scale.
    yaw = {k: np.arctan2(*(E[k] @ inv(odo[k]))[[1, 0], 0]) for k in range(n)}
    rows, p_prev, q_prev = [], None, None
    for fi, row in enumerate(odo_f):
        k = max(int(np.searchsorted(kf_frames, fi, side="right")) - 1, 0)
        Rz = Rot.from_euler("z", yaw[k])
        p = row[1:4]
        P = p.copy() if p_prev is None else P + Rz.apply(p - p_prev)
        p_prev = p
        rows.append([row[0], *P, *(Rz * Rot.from_quat(row[4:8])).as_quat()])
    np.savetxt(a.out + name + ".yaw", np.array(rows), fmt="%.0f" + " %.6f" * 3 + " %.9f" * 4)
print(f"wrote {a.out} (each keyframe from its last window), {a.out}.first (its first window), and .yaw of each (heading only)", flush=True)
