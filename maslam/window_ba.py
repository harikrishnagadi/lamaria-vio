"""Online visual-inertial windows over v4's keyframes: settle the slowly wandering gyro bias that the 4 s smoother cannot.

After the factory IMU model, the gyro bias still wanders by ~2-4e-3 rad/s over minutes; inside v4's 4 s window that is a
fraction of a degree, invisible, so the heading drifts (R_12: ~27 deg over 17 min). visloc-rs's answer, reproduced here:
every `--every` s, solve the last `--span` s of 2 Hz keyframes with IMU factors between them and ORB features matched
across the whole window (up to 128 s apart, verified by an essential matrix so the drifting odometry cannot pick them).
Each window sees no later data and starts from the previous one; its first keyframe is held at the previous estimate.
Input: the loop-closure keyframe database (`<run>.txt.loopdb.pkl`) and the per-frame odometry (`<run>.txt.odo`).
usage: python window_ba.py <run>.txt R_12_10cp --imu_rect --calib calib_devA_rect.npy --out out.txt
"""
import argparse
import multiprocessing as mp
import os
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
ap.add_argument("--lm_rtol", type=float, default=1e-5, help="stop LM once the error drops by less than this fraction per "
                "iteration (GTSAM's default 1e-5); a window warm-started from the last one converges sooner with a looser one")
ap.add_argument("--lm_keep", action="store_true", help="--causal: carry each solved landmark into the next window (in its "
                "anchor keyframe's body frame, so pose-graph loop corrections move it too); triangulate only new tracks")
ap.add_argument("--odo_sigma", type=float, nargs=2, default=None, metavar=("ROT", "TRANS"),
                help="v4 relative motion between consecutive keyframes as a soft factor (rad, m per 0.5 s step)")
ap.add_argument("--odo_trust", help="analysis/trust_predict.py's per-keyframe predicted v4 step error: the odo link into a "
                "keyframe gets translation sigma = predicted error / sqrt(3) per axis (rotation keeps --odo_sigma's)")
ap.add_argument("--odo_loose", type=float, default=None, help="--toe_online: odo link translation sigma once the toe-in is "
                "measured (stereo then sets scale); --odo_sigma's until then, where the IMU alone would have to")
ap.add_argument("--tri_px", type=float, default=4.0, help="triangulation gate: max reprojection error with the current poses")
ap.add_argument("--px", type=float, default=1.0, help="pixel noise of a keypoint")
ap.add_argument("--abrw", type=float, default=DEFAULT_NOISE[2], help="accel bias random walk (m/s^2/sqrt(s)); on a straight walk a wandering accel bias trades against scale")
ap.add_argument("--warmup", type=float, default=0.0, help="seconds after the start with a 10x looser gyro bias random walk (device warming up)")
ap.add_argument("--loop_rot_sigma", type=float, default=None, help="--loops_inplace: loop rotation sigma (rad); loose = translation only")
ap.add_argument("--loops_inplace", action="store_true", help="close v4's stored loops (loopdb) over the window trajectory with LoopCloser's pose graph, in place (all outputs)")
ap.add_argument("--loops", action="store_true", help="re-apply v4's accepted loops (loopdb) as a pose graph over the window poses")
ap.add_argument("--init", help="pass mode: start every keyframe from this trajectory (.txt, ns), e.g. the windows' output, "
                "with velocity and bias from its run's .states.npz when present")
ap.add_argument("--drop", type=float, nargs="*", default=[], help="after the first solve, drop observations further off than "
                "each of these px in turn and solve again (visloc-rs: 10 then 3)")
ap.add_argument("--band", type=int, default=0, help="a landmark keeps only observations within this many keyframes of its first (0 = all)")
ap.add_argument("--sift", type=int, default=0, help="SIFT features per keyframe image instead of the loop closer's ORB (visloc-rs: 1500); 0 = ORB")
ap.add_argument("--contrast", type=float, default=0.04, help="SIFT contrast threshold (OpenCV default 0.04; visloc-rs 0.01)")
ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="processes for SIFT and matching (the result does not depend on it)")
ap.add_argument("--min_obs", type=int, default=3, help="shortest track kept (views)")
ap.add_argument("--max_lm", type=int, default=150, help="new landmarks per keyframe (subsampled tracks)")
ap.add_argument("--stereo", type=float, default=0, help="also match cam0 with cam1 in each keyframe, kept within this many px "
                "of the factory epipolar line (0 = off): the 2-camera baseline gives the solve metric scale without acceleration")
ap.add_argument("--stereo_zmax", type=float, default=0, help="keep stereo matches nearer than this (m, 0 = all): far "
                "stereo depth mostly measures the rig's toe-in error (1% scale at 18 m per 0.004 deg), not depth")
ap.add_argument("--toe", type=float, default=0, help="rotate cam1 by this many deg about the toe-in axis (normal to the "
                "baseline and its optical axis); per walk, GT-free from analysis/stereo_depth.py with the same --calib")
ap.add_argument("--toe_schedule", help="file of 't_s toe_deg' rows (t from the walk's first keyframe): cam1 toe-in "
                "through the walk, fixed, interpolated per keyframe; GT-free from analysis/stereo_depth.py segments")
ap.add_argument("--ext_segments", type=int, default=0, help="pass mode: estimate each camera's rotation in this many equal "
                "time segments of the walk (visloc-rs: 8; the glasses flex over a recording); 0 = factory rotations")
ap.add_argument("--ext_seg_sigma", type=float, default=0.05, help="rotation change between consecutive segments (deg)")
ap.add_argument("--ext_sigma", type=float, default=0.5, help="prior on each segment's rotation correction (deg)")
ap.add_argument("--causal", action="store_true", help="windows mode, online: each window's tracks come only from matches "
                "among keyframes up to its end; writes .causal, each frame = its VIO pose carried on the newest window "
                "that had finished computing by then (one solver thread, measured wall time; a solver that falls behind "
                "skips to the newest window, as a live system would)")
ap.add_argument("--anchor", type=float, default=0, help="--causal: the live correction is the mean over the window's "
                "keyframes in its last this many seconds (0 = its newest keyframe only, the least constrained one)")
ap.add_argument("--online_loops", action="store_true", help="--causal: after each window, its new keyframes are checked "
                "against older keyframes nearby (revisit.py's checks: SIFT, essential matrix, PnP on the landmarks the older one "
                "was solved with, drift gate); new loop edges run a pose graph over all keyframes so far, moving the current "
                "window (and the next one's start) onto the old map, as VINS-Mono's loop closure")
ap.add_argument("--lc_min_gap", type=int, default=64, help="--online_loops: keyframes between the two visits")
ap.add_argument("--lc_dist", type=float, default=15.0, help="--online_loops: horizontal distance of the two keyframes (m)")
ap.add_argument("--lc_cands", type=int, default=3, help="--online_loops: nearest older keyframes tried per new keyframe")
ap.add_argument("--lc_gate", type=float, nargs=3, default=[0.3, 0.01, 2.0], metavar=("BASE", "RATE", "MAX_ROT"))
ap.add_argument("--toe_online", type=float, default=0, help="--causal: measure cam1's toe-in while walking, GT-free as "
                "analysis/stereo_depth.py (stereo depth vs the windows' motion depth of landmarks with no stereo observation), "
                "from this many seconds on (0 = off); stereo matches join tracks only once it is measured, and cam1 projects "
                "with the newest measurement")
ap.add_argument("--toe_kf", type=float, nargs=2, default=None, metavar=("Q", "GATE"),
                help="--toe_online: toe-in as a random-walk state (Q deg^2/s), a Kalman update per window from that window's "
                "rows (variance by bootstrap); stereo joins once the posterior std is below GATE deg")
ap.add_argument("--odo_scale", type=float, default=None, help="--odo_sigma: the odo link's translation times a scale state "
                "per 60 s piece (random walk of this sigma between pieces): Basalt's shape, a scale that only changes slowly")
ap.add_argument("--toe_mem", type=float, default=0, help="--toe_online: measure from the last this many seconds (0 = all so far)")
ap.add_argument("--live_scale", action="store_true", help="--causal: carry the live pose from the newest keyframe with "
                "Basalt's motion scaled by the window's own scale of it (keyframe path length ratio), not Basalt's scale")
ap.add_argument("--revisits", help="second pass: revisit matches (revisit.py's .revisits.npz) join the tracks; start it "
                "from revisit.py's loop-corrected trajectory (--init), or the revisit observations fail the checks")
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
NOISE = DEFAULT_NOISE[:2] + (a.abrw, DEFAULT_NOISE[3])
imu = IMUHandler(f"{base}/imu_rect.txt" if a.imu_rect else f"{base}/imu.txt", noise=NOISE)
imu.t = imu.t - cal[0] * 1e-3
# shortcut: a step from 10x to 1x at --warmup s, not visloc-rs's decay; upgrade if warm-up helps on the dev walks
imu_warm = IMUHandler(f"{base}/imu_rect.txt" if a.imu_rect else f"{base}/imu.txt", noise=NOISE[:3] + (10 * NOISE[3],))
imu_warm.t = imu.t
inv = np.linalg.inv
TOE_AX = np.cross([0, 0, 1.0], inv(inv(Tbc[0]) @ Tbc[1])[:3, 3]); TOE_AX /= np.linalg.norm(TOE_AX)


def toe_T(deg):   # cam1 rotated about the toe-in axis (normal to the baseline and its optical axis)
    return np.block([[cv2.Rodrigues(TOE_AX * np.radians(deg))[0], np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])


if a.toe:   # the glasses' frame flexes per walk; same rotation as analysis/stereo_depth.py's TOE_FIX
    Tbc[1] = Tbc[1] @ toe_T(a.toe)

# ---- SIFT on each keyframe's two images (cached next to the run; from window_sift.py) ----
if a.sift:
    fcache = a.run + f".sift{a.sift}c{a.contrast}.pkl"
    try:
        feats = pickle.load(open(fcache, "rb"))
    except FileNotFoundError:
        t0 = time.time()
        names = {c: np.loadtxt(f"{base}/camstamp_cam{c}.txt", dtype=str)[10:] for c in (0, 1)}   # v4's frame list (it skips the first 10)

        def sift_kf(k):
            sift, f = cv2.SIFT_create(a.sift, contrastThreshold=a.contrast), {}
            for c in (0, 1):
                assert abs(float(names[c][k["i"], 0]) - k["t"]) < 0.02, "keyframe index does not match the image list"
                kp, d = sift.detectAndCompute(cv2.imread(f"{base}/{a.seq}/aria/cam{c}/data/{names[c][k['i'], 1]}", cv2.IMREAD_GRAYSCALE), None)
                f[c] = dict(qpts=np.float32([p.pt for p in kp]), qdesc=d if d is not None else np.zeros((0, 128), np.float32))
            return f
        with mp.get_context("fork").Pool(a.jobs) as pool:
            feats = pool.map(sift_kf, kfs, chunksize=4)
        pickle.dump(feats, open(fcache, "wb"))
        print(f"SIFT: {np.mean([len(f[0]['qpts']) for f in feats]):.0f} per image, {time.time() - t0:.0f}s", flush=True)
    for k, f in zip(kfs, feats):
        k["v"] = f

# ---- matches across keyframes, verified by an essential matrix (independent of the odometry) ----
t0 = time.time()
bf = cv2.BFMatcher(cv2.NORM_L2 if a.sift else cv2.NORM_HAMMING)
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


def components():
    """tracks: connected components of the match graph with >= min_obs views, none seeing the same image twice"""
    groups = {}
    for node in set(parent) | set(parent.values()):   # a set's root has no entry of its own, only its children do
        groups.setdefault(find(node), []).append(node)
    return [sorted(v) for v in groups.values() if len(v) >= a.min_obs and len({(k, c) for k, c, _ in v}) == len(v)]


cache = a.run + (f".sift{a.sift}c{a.contrast}m{a.min_obs}" if a.sift else "") + f".tracks{'_'.join(map(str, a.offsets))}" \
    + (f"s{a.stereo:g}" if a.stereo else "") + (f"t{a.toe:g}" if a.toe and a.stereo else "") + (f"z{a.stereo_zmax:g}" if a.stereo_zmax and a.stereo else "") \
    + (".edges" if a.causal else "") + ".r.pkl"   # depends only on the run, features, offsets and stereo; .r: with each set's root
T01 = inv(Tbc[0]) @ Tbc[1]   # cam1 -> cam0: X0 = R X1 + t
E01 = np.cross(np.eye(3), T01[:3, 3]) @ T01[:3, :3]   # [t]x R: x0^T E x1 = 0 in normalised coordinates
try:
    tracks, n_pairs = pickle.load(open(cache, "rb"))
except FileNotFoundError:
    n_pairs = n_stereo = 0

    def match_kf(j):
        """keyframe j against the earlier keyframes at the offsets: [(i, c, its inlier (feature in i, feature in j) pairs)]"""
        cv2.setRNGSeed(j)   # RANSAC's samples depend on the keyframe only, not on the process that matched it
        out = []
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
                out.append((i, c, [(m.trainIdx, m.queryIdx) for m, ok in zip(good, inl.ravel()) if ok]))
        return out
    pool = mp.get_context("fork").Pool(a.jobs)
    edges = []   # --causal: [(i, c, pairs)] per keyframe j, stereo as (j, -1, pairs); unions replayed per window
    for j, res in enumerate(pool.imap(match_kf, range(n), chunksize=4)):   # unions in the serial order; components do not depend on it
        edges.append([])
        for i, c, pairs in res:
            if a.causal:
                edges[j].append((i, c, pairs))
            for fi, fj in pairs if not a.causal else ():
                union((i, c, fi), (j, c, fj))
            n_pairs += 1
        v0, v1 = kfs[j]["v"].get(0), kfs[j]["v"].get(1)
        if a.stereo and v0 is not None and v1 is not None and len(v0["qdesc"]) >= 20 and len(v1["qdesc"]) >= 20:
            good = [m for m, m2 in (p for p in bf.knnMatch(v0["qdesc"], v1["qdesc"], k=2) if len(p) == 2)
                    if m.distance < 0.8 * m2.distance]
            if good:
                x0 = np.c_[np.float64([v0["qpts"][m.queryIdx] for m in good]), np.ones(len(good))] @ inv(Ks[0]).T
                x1 = np.c_[np.float64([v1["qpts"][m.trainIdx] for m in good]), np.ones(len(good))] @ inv(Ks[1]).T
                l0, l1 = x1 @ E01.T, x0 @ E01   # epipolar lines in image 0 and image 1
                r = np.einsum("ij,ij->i", x0, l0)
                sampson = r ** 2 / (l0[:, 0] ** 2 + l0[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2)
                keep = np.sqrt(sampson) * Ks[0][0, 0] < a.stereo
                if a.stereo_zmax:   # depth in cam0 from the pair (normalised coordinates, cam1 -> cam0 = T01)
                    Xh = cv2.triangulatePoints(np.eye(3, 4), inv(T01)[:3], x0[:, :2].T, x1[:, :2].T)
                    z = Xh[2] / Xh[3]
                    keep &= (z > 0.3) & (z < a.stereo_zmax)
                st_pairs = [(m.queryIdx, m.trainIdx) for m, ok in zip(good, keep) if ok]
                n_stereo += len(st_pairs)
                if a.causal:
                    edges[j].append((j, -1, st_pairs))
                for f0, f1 in st_pairs if not a.causal else ():
                    union((j, 0, f0), (j, 1, f1))
    pool.close()
    tracks = edges if a.causal else components()
    print(f"stereo: {n_stereo} cam0-cam1 matches", flush=True)
    pickle.dump((tracks, n_pairs), open(cache, "wb"))
if a.causal:   # tracks are rebuilt per window from these
    edges, tracks = tracks, []
    parent, nodes_by_kf, replayed = {}, {}, -1


def replay(upto):
    """--causal: union the matches whose newer keyframe is <= upto, in keyframe order (only the past joins tracks)"""
    global replayed
    for j in range(replayed + 1, upto + 1):
        for i, c, pairs in edges[j]:
            if c < 0 and a.toe_online and cur_toe is None:   # stereo waits for the toe-in measurement
                continue
            for fi, fj in pairs:
                p, q = ((j, 0, fi), (j, 1, fj)) if c < 0 else ((i, c, fi), (j, c, fj))
                union(p, q)
                nodes_by_kf.setdefault(p[0], set()).add(p); nodes_by_kf.setdefault(q[0], set()).add(q)
    replayed = max(replayed, upto)


def window_tracks(ks):
    """--causal: tracks of one window, from its keyframes' nodes, capped per keyframe like the full-walk tracks"""
    groups = {}
    for k in ks:
        for node in nodes_by_kf.get(k, ()):
            groups.setdefault(find(node), []).append(node)
    trs = [sorted(v) for v in groups.values() if len(v) >= a.min_obs and len({(k, c) for k, c, _ in v}) == len(v)]
    by = {}
    for ti, tr in enumerate(trs):
        by.setdefault(tr[0][0], []).append(ti)
    return trs, {ti for ts_ in by.values() for ti in sorted(ts_, key=lambda ti: -len(trs[ti]))[:a.max_lm]}
if a.revisits:
    rv = np.load(a.revisits)
    parent = {}
    for tr in tracks:
        for o in tr[1:]:
            union(tr[0], o)
    for (ka, ca, kb, cb), (fa, fb) in zip(rv["pairs"].tolist(), rv["matches"].tolist()):
        union((ka, ca, fa), (kb, cb, fb))
    n_before, tracks = len(tracks), components()
    print(f"revisits: {len(rv['matches'])} matches; {n_before} tracks -> {len(tracks)}", flush=True)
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
Tbl = dict(Tbc)   # live body->camera: cam1 follows --toe_online's measurement
kt = np.array([k["t"] for k in kfs])
if a.toe_schedule:   # on top of --toe; shortcut: triangulation and the stereo gate keep the fixed cam1, fine within ~0.2 deg
    ts_, toes_ = np.loadtxt(a.toe_schedule, ndmin=2).T
    gBk = {(k, 1): gtsam.Pose3(Tbc[1] @ toe_T(np.interp(kt[k] - kt[0], ts_, toes_))) for k in range(len(kt))}
else:
    gBk = {}
odo = {k: kfs[k]["T"] for k in range(n)}
est_T = {}                     # latest estimate per keyframe
est_v, est_b = {}, {}
first_T = {}                   # estimate from the first window that solved it (<= `every` s after the keyframe)
EXT = a.ext_segments if a.span <= 0 else 0   # per-camera rotations in time segments: pass mode only
trust = dict(zip(np.load(a.odo_trust)["k"].tolist(), np.load(a.odo_trust)["trans_m"].tolist())) if a.odo_trust else {}


def Cs(k, c):   # camera pose of keyframe k, camera c (only with --ext_segments)
    return gtsam.symbol("c", 2 * k + c)


def Ds(c, s):   # rotation correction of camera c in segment s
    return gtsam.symbol("d", c * max(EXT, 1) + s)


def piece(k):   # --odo_scale: 60 s piece of keyframe k
    return int((kt[k] - kt[0]) // 60)


def S_(k):
    return gtsam.symbol("s", piece(k))


def seg(k):
    return min(int((kt[k] - kt[0]) / (kt[-1] - kt[0] + 1e-9) * EXT), EXT - 1)


est_D = {(c, s): gtsam.Rot3() for c in (0, 1) for s in range(EXT)}
CAM_TIE = gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)
D_ROT = np.vstack([np.eye(3), np.zeros((3, 3))])   # a rotation increment as a Pose3 increment (rotation first)


def cam_tie(c):
    """C = X Tbc Pose3(D, 0): a keyframe's camera pose rides on its body pose and its segment's rotation correction"""
    def f(this, values, H):
        ks_ = this.keys()
        Xk, D, C = values.atPose3(ks_[0]), values.atRot3(ks_[1]), values.atPose3(ks_[2])
        BD = gB[c].compose(gtsam.Pose3(D, np.zeros(3)))
        Q = Xk.compose(BD)
        if H is not None:   # first order around a zero error: the tie is tight
            H[0] = BD.inverse().AdjointMap()
            H[1] = D_ROT
            H[2] = -Q.inverse().compose(C).AdjointMap()
        return gtsam.Pose3.Logmap(C.between(Q))
    return f


def init_from(k_ref, k):
    """Odometry of k carried on the reference keyframe's correction."""
    return est_T[k_ref] @ inv(odo[k_ref]) @ odo[k]


TCW = {}   # (k, c) -> camera-from-world under est_T, cleared whenever est_T moves (identical results, no per-observation inverse)


def tcw(T, k, c):
    if T is not est_T:
        return inv(T[k] @ Tbl[c])
    if (k, c) not in TCW:
        TCW[k, c] = inv(T[k] @ Tbl[c])
    return TCW[k, c]


def in_view(obs, T, Xw):
    """in front of every camera and reprojecting within tri_px"""
    for k, c, f in obs:
        Tcw = tcw(T, k, c); pc = Tcw[:3, :3] @ Xw + Tcw[:3, 3]
        if pc[2] < 0.3 or pc[2] > 150:
            return False
        uv = (Ks[c] @ pc)[:2] / pc[2]
        if np.linalg.norm(uv - kfs[k]["v"][c]["qpts"][f]) > a.tri_px:
            return False
    return True


def triangulate(obs, T):
    A = []
    for k, c, f in obs:
        Tcw = tcw(T, k, c); P = Ks[c] @ Tcw[:3]
        u, v = kfs[k]["v"][c]["qpts"][f]
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    _, _, Vt = np.linalg.svd(np.array(A)); Xh = Vt[-1]
    if abs(Xh[3]) < 1e-9:
        return None
    Xw = Xh[:3] / Xh[3]
    return Xw if in_view(obs, T, Xw) else None


lm_keep = {}   # --lm_keep: track root -> (anchor keyframe, landmark in its body frame)
lm_at, lc_edges = {}, []   # --online_loops: (k, c, f) -> landmark in keyframe k's body frame; edges
toe_kf = [0.0, 0.5 ** 2, None, 0]   # --toe_kf: mean (deg), variance, time of the last update, first row not yet used
est_s = {}   # --odo_scale: scale per 60 s piece
cur_toe, toe_rows = None, []   # --toe_online: newest measurement (deg, None until measured); (t, 1/Z_motion, 1/Z_stereo)


def toe_measure(new, lm_obs, r):
    """stereo_depth.py on the new keyframes (stride 2): factory-extrinsic stereo depth of cam0 features vs the window's
    depth of the same landmark, only landmarks this keyframe does not also see in cam1 (no stereo factor on them)"""
    P1 = Ks[1] @ inv(T01)[:3]
    X_of = {}
    for ti, obs in lm_obs.items():
        cams = {}
        for k, c, f in obs:
            cams.setdefault(k, {})[c] = f
        for k, cf in cams.items():
            if 0 in cf and 1 not in cf:
                X_of[k, cf[0]] = ti
    for k in new[::2]:
        v0, v1 = kfs[k]["v"][0], kfs[k]["v"][1]
        if len(v0["qdesc"]) < 20 or len(v1["qdesc"]) < 20:
            continue
        good = [m for m, m2 in (p for p in bf.knnMatch(v0["qdesc"], v1["qdesc"], k=2) if len(p) == 2)
                if m.distance < 0.8 * m2.distance and (k, m.queryIdx) in X_of]
        if len(good) < 5:
            continue
        p0 = np.float64([v0["qpts"][m.queryIdx] for m in good]); p1 = np.float64([v1["qpts"][m.trainIdx] for m in good])
        x0 = np.c_[p0, np.ones(len(p0))] @ inv(Ks[0]).T; x1 = np.c_[p1, np.ones(len(p1))] @ inv(Ks[1]).T
        l0, l1 = x1 @ E01.T, x0 @ E01
        ok = np.sqrt(np.einsum("ij,ij->i", x0, l0) ** 2 / (l0[:, 0] ** 2 + l0[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2)) * Ks[0][0, 0] < 1.5
        if ok.sum() < 5:
            continue
        Xs = cv2.triangulatePoints(Ks[0] @ np.eye(3, 4), P1, p0[ok].T, p1[ok].T); zs = Xs[2] / Xs[3]
        Tw0 = est_T[k] @ Tbl[0]
        Xm = np.array([np.asarray(r.atPoint3(L(X_of[k, m.queryIdx]))) for m, o in zip(good, ok) if o])
        zm = ((Xm - Tw0[:3, 3]) @ Tw0[:3, :3])[:, 2]
        keep = (zm > 1.0) & (zm < 80) & (zs > 0.3)
        toe_rows.extend((kt[k], 1 / u, *q0, *q1) for u, q0, q1 in zip(zm[keep], p0[ok][keep], p1[ok][keep]))


def toe_off(d, deg):
    """stereo_depth.py's toe-in-only statistic with cam1 turned by deg: medians of 1/Z_stereo - 1/Z_motion over 10
    quantile bins of 1/Z_motion, their median (1/m)"""
    Xs = cv2.triangulatePoints(Ks[0] @ np.eye(3, 4), Ks[1] @ inv(T01 @ toe_T(deg))[:3], d[:, 2:4].T, d[:, 4:6].T)
    v, u = Xs[3] / Xs[2], d[:, 1]
    edges_ = np.quantile(u, np.linspace(0, 1, 11))
    off = [np.median(v[m]) - np.median(u[m]) for lo, hi in zip(edges_[:-1], edges_[1:]) for m in [(u >= lo) & (u < hi)] if m.sum() > 20]
    return np.median(off) if off else None


def toe_fit(d):
    """the toe-in that zeroes toe_off, as the offline scan (secant from 0 and 0.3 deg); None if it does not settle"""
    x0, x1 = 0.0, 0.3
    f0, f1 = toe_off(d, x0), toe_off(d, x1)
    for _ in range(6):
        if f0 is None or f1 is None or f1 == f0:
            return None
        x0, f0, x1 = x1, f1, x1 - f1 * (x1 - x0) / (f1 - f0)
        f1 = toe_off(d, x1)
        if f1 is not None and abs(x1 - x0) < 1e-3:
            break
    return x1 if f1 is not None and abs(x1) < 2 else None


def toe_kf_update(d, t):
    """--toe_kf: one window's rows -> toe measurement and bootstrap variance -> random-walk Kalman update of toe_kf"""
    z = toe_fit(d)
    if z is None:
        return
    rng = np.random.default_rng(len(d))
    zb = [x for x in (toe_fit(d[rng.integers(0, len(d), len(d))]) for _ in range(20)) if x is not None]
    if len(zb) < 10:
        return
    m, P, t0, _ = toe_kf
    P += a.toe_kf[0] * (t - t0) if t0 is not None else 0.0
    R = np.var(zb); K = P / (P + R)
    toe_kf[:3] = [m + K * (z - m), (1 - K) * P, t]


def odo_scaled_factor(Mrel, k1, k2, ks_, noise):
    """Basalt's step Mrel with its translation times the scale state ks_: error Logmap(M(s)^-1 X1^-1 X2)"""
    Ro, to = gtsam.Rot3(Mrel[:3, :3]), Mrel[:3, 3]

    def f(this, v, H):
        X1, X2, s_ = v.atPose3(k1), v.atPose3(k2), v.atVector(ks_)[0]
        H1, H2, HL = (np.zeros((6, 6), order="F") for _ in range(3))
        Rel = X1.between(X2, H1, H2)
        e = gtsam.Pose3.Logmap(gtsam.Pose3(Ro, s_ * to).inverse().compose(Rel), HL)
        if H is not None:
            eh = gtsam.Pose3.Logmap(gtsam.Pose3(Ro, (s_ + 1e-6) * to).inverse().compose(Rel))
            H[0], H[1], H[2] = HL @ H1, HL @ H2, ((eh - e) / 1e-6).reshape(6, 1)
        return e
    return gtsam.CustomFactor(noise, [k1, k2, ks_], f)


def scale_rw_factor(ka, kb, sig):
    def f(this, v, H):
        if H is not None:
            H[0], H[1] = -np.ones((1, 1)), np.ones((1, 1))
        return v.atVector(kb) - v.atVector(ka)
    return gtsam.CustomFactor(gtsam.noiseModel.Isotropic.Sigma(1, sig), [ka, kb], f)


def lc_verify(ka, ca, kb, cb):
    """revisit.py's verify: mutual ratio-test SIFT matches kept by an essential matrix that agrees with the estimates'
    relative rotation within 10 deg"""
    fa, fb = kfs[ka]["v"][ca], kfs[kb]["v"][cb]
    if min(len(fa["qdesc"]), len(fb["qdesc"])) < 25:
        return None
    best_a = np.full(len(fb["qdesc"]), -1)
    for m in bf.match(fb["qdesc"], fa["qdesc"]):
        best_a[m.queryIdx] = m.trainIdx
    m = np.array([(i, m0.trainIdx) for i, (m0, m1) in enumerate(bf.knnMatch(fa["qdesc"], fb["qdesc"], k=2))
                  if m0.distance < 0.8 * m1.distance and m0.distance < 300 and best_a[m0.trainIdx] == i], int).reshape(-1, 2)
    if len(m) < 25:
        return None
    pa = cv2.undistortPoints(fa["qpts"][m[:, 0]][:, None].astype(np.float64), Ks[ca], None)[:, 0]
    pb = cv2.undistortPoints(fb["qpts"][m[:, 1]][:, None].astype(np.float64), Ks[cb], None)[:, 0]
    E, mask = cv2.findEssentialMat(pa, pb, np.eye(3), cv2.RANSAC, 0.999, 1.0 / Ks[cb][0, 0])
    if E is None or mask is None or E.shape != (3, 3) or mask.sum() < 25:
        return None
    mask = mask.ravel().astype(bool)
    _, R_est, _, _ = cv2.recoverPose(E, pa[mask], pb[mask], np.eye(3))
    R_ba = (est_T[kb] @ Tbl[cb])[:3, :3].T @ (est_T[ka] @ Tbl[ca])[:3, :3]
    return m[mask] if np.degrees(np.arccos(np.clip((np.trace(R_est.T @ R_ba) - 1) / 2, -1, 1))) <= 10 else None


def lc_edge(k3, c3, f3, k2, c2, f2):
    """revisit.py's edge: k2's body in k3's, by PnP of k2's features against the landmarks k3's were solved with; None
    if too few, or if it disagrees with the estimates by more than the drift gate"""
    ok = [i for i, f in enumerate(f3) if (k3, c3, f) in lm_at]
    if len(ok) < 15:
        return None
    P3 = np.array([lm_at[k3, c3, f3[i]] for i in ok])
    P2 = kfs[k2]["v"][c2]["qpts"][f2[ok]].astype(np.float64)
    found, rvec, tvec, inl = cv2.solvePnPRansac(P3, P2, Ks[c2], None, iterationsCount=200, reprojectionError=3.0, confidence=0.999)
    if not found or inl is None or len(inl) < 15:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(P3[inl[:, 0]], P2[inl[:, 0]], Ks[c2], None, rvec, tvec)
    Tcw = np.eye(4); Tcw[:3, :3] = cv2.Rodrigues(rvec)[0]; Tcw[:3, 3] = tvec.ravel()
    rel = inv(Tcw) @ inv(Tbl[c2])
    dev = inv(inv(est_T[k3]) @ est_T[k2]) @ rel
    if np.linalg.norm(dev[:3, 3]) > a.lc_gate[0] + a.lc_gate[1] * abs(kt[k2] - kt[k3]) or \
            np.degrees(np.linalg.norm(Rot.from_matrix(dev[:3, :3]).as_rotvec())) > a.lc_gate[2]:
        return None
    return k3, k2, rel


def close_loops(new):
    """new keyframes against the nearest older ones; any new edge: pose graph over keyframes 0..newest, all edges so far"""
    n_before = len(lc_edges)
    for kb in new[::2]:
        old = np.arange(0, kb - a.lc_min_gap, 2)
        if not len(old):
            continue
        d = np.linalg.norm(np.array([est_T[k][:2, 3] for k in old]) - est_T[kb][:2, 3], axis=1)
        for ka in old[np.argsort(d)[:a.lc_cands]][np.sort(d)[:a.lc_cands] < a.lc_dist].tolist():
            for ca in (0, 1):
                for cb in (0, 1):
                    if (est_T[ka] @ Tbl[ca])[:3, 2] @ (est_T[kb] @ Tbl[cb])[:3, 2] < np.cos(np.radians(60)):
                        continue
                    m = lc_verify(ka, ca, kb, cb)
                    if m is None:
                        continue
                    for e in (lc_edge(ka, ca, m[:, 0], kb, cb, m[:, 1]), lc_edge(kb, cb, m[:, 1], ka, ca, m[:, 0])):
                        lc_edges.extend([e] if e is not None else [])
    if len(lc_edges) == n_before:
        return 0
    top = max(new)
    g, vals = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for k in range(top + 1):
        vals.insert(X(k), gtsam.Pose3(est_T[k]))
    g.add(gtsam.PriorFactorPose3(X(0), gtsam.Pose3(est_T[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    step = gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.full(3, 2e-4), np.full(3, 0.02)])
    for k in range(top):
        g.add(gtsam.BetweenFactorPose3(X(k), X(k + 1), gtsam.Pose3(inv(est_T[k]) @ est_T[k + 1]), step))
    loop = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(1.0),
                                          gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.full(3, 0.005), np.full(3, 0.1)]))
    for k3, k2, rel in lc_edges:
        g.add(gtsam.BetweenFactorPose3(X(k3), X(k2), gtsam.Pose3(rel), loop))
    res = gtsam.LevenbergMarquardtOptimizer(g, vals, gtsam.LevenbergMarquardtParams()).optimize()
    for k in range(top + 1):   # velocities turn with their keyframe; landmarks are body-local, so they ride along
        Tn = res.atPose3(X(k)).matrix()
        est_v[k] = Tn[:3, :3] @ est_T[k][:3, :3].T @ est_v[k]
        est_T[k] = Tn
    return len(lc_edges) - n_before


if a.init:   # batch pass after the recording (visloc-rs lamaria_batch_ba.py): one solve from a finished trajectory
    tr = np.loadtxt(a.init)
    tt = tr[:, 0] / 1e9
    j = np.clip(np.searchsorted(tt, kt), 1, len(tt) - 2)
    st = np.load(a.init.split(".txt")[0] + ".txt.states.npz") if a.init.endswith((".first.loop", ".first", ".loop")) else None
    for k in range(n):
        Tk = np.eye(4); Tk[:3, :3] = Rot.from_quat(tr[j[k], 4:8]).as_matrix(); Tk[:3, 3] = tr[j[k], 1:4]
        est_T[k] = Tk
        if st is not None:   # the solved velocity, turned by any loop correction since (rv.loop); finite differences of
            est_v[k] = Tk[:3, :3] @ st["T"][k][:3, :3].T @ st["v"][k]   # the per-frame output jump at keyframe switches
        else:
            est_v[k] = (tr[j[k] + 1, 1:4] - tr[j[k] - 1, 1:4]) / (tt[j[k] + 1] - tt[j[k] - 1])
        est_b[k] = gtsam.imuBias.ConstantBias(st["b"][k, :3], st["b"][k, 3:]) if st is not None else gtsam.imuBias.ConstantBias()
    print(f"pass from {a.init}{' with its states' if st is not None else ''}", flush=True)
t_run = time.time()
w_end = kt[-1] if a.span <= 0 else kt[0] + a.every   # span 0: one window over the whole walk
n_win, wins, lc_done, toe_done = 0, [], -1, -1   # wins: (time its result is ready, window end, correction of its newest keyframe)
while True:
    last = int(np.searchsorted(kt, w_end, side="right")) - 1
    first = 0 if a.span <= 0 else int(np.searchsorted(kt, w_end - a.span))
    ks = list(range(first, last + 1))
    # initial values: solved keyframes keep their estimate, new ones ride on the newest solved one
    solved = sorted(k for k in est_T if k <= last)
    for k in range(last + 1):   # also keyframes a skipped-over stretch never put in a window (a causal solver that fell behind)
        if k not in est_T:
            ref = max((s for s in solved if s < k), default=None)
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
            if not ks or k < ks[0]:   # skipped over, never in a window: its first (causal) estimate is this Basalt-carried one
                first_T.setdefault(k, est_T[k])
    if not ks:   # a solver this far behind has no keyframes left in reach: the walk ends on Basalt's carried poses
        break
    kset = set(ks)
    t_win = time.time(); TM = {}; IT = 0   # WBA_TIMES: per-window stage times (diagnosis), LM iterations
    TCW.clear()
    if a.causal:
        replay(last)
        tracks, keep = window_tracks(ks)
    TM["tracks"] = time.time() - t_win
    lm_obs, lm_X = {}, {}   # landmark -> observations used, initial point
    for ti in keep:
        obs = [o for o in tracks[ti] if o[0] in kset and (not a.band or o[0] - tracks[ti][0][0] <= a.band)]
        if len(obs) < a.min_obs:
            continue
        kept = lm_keep.get(find(tracks[ti][0])) if a.lm_keep else None
        Xw = None
        if kept is not None:
            Xw = (est_T[kept[0]] @ np.r_[kept[1], 1])[:3]
            Xw = Xw if in_view(obs, est_T, Xw) else None
        Xw = triangulate(obs, est_T) if Xw is None else Xw
        if Xw is not None:
            lm_obs[ti], lm_X[ti] = obs, Xw
    r = None
    for thr in [None] + a.drop:   # --drop: between solves, drop observations further off than thr px (visloc-rs's pass)
        if thr is not None and r is not None:
            n_drop = 0
            for ti in list(lm_obs):
                Xw = r.atPoint3(L(ti))
                ok = []
                for k, c, f in lm_obs[ti]:
                    try:
                        Pc = r.atPose3(Cs(k, c)) if EXT else r.atPose3(X(k)).compose(gBk.get((k, c), gB[c]))
                        uv = gtsam.PinholeCameraCal3_S2(Pc, gK[c]).project(Xw)
                        good = np.linalg.norm(np.asarray(uv) - kfs[k]["v"][c]["qpts"][f]) <= thr
                    except Exception:   # behind the camera (cheirality)
                        good = False
                    ok += [(k, c, f)] if good else []
                n_drop += len(lm_obs[ti]) - len(ok)
                if len(ok) < 2:
                    del lm_obs[ti]
                else:
                    lm_obs[ti], lm_X[ti] = ok, np.asarray(Xw)
            print(f"  dropped {n_drop} observations over {thr} px; {len(lm_obs)} landmarks left", flush=True)
        TM["triangulate"] = time.time() - t_win - sum(TM.values())
        g, vals = gtsam.NonlinearFactorGraph(), gtsam.Values()
        k0 = ks[0]
        g.add(gtsam.PriorFactorPose3(X(k0), gtsam.Pose3(est_T[k0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
        g.add(gtsam.PriorFactorVector(V(k0), est_v[k0], gtsam.noiseModel.Isotropic.Sigma(3, 0.1)))
        g.add(gtsam.PriorFactorConstantBias(B(k0), est_b[k0],
                                            gtsam.noiseModel.Diagonal.Sigmas(np.r_[0.05 * np.ones(3), 0.005 * np.ones(3)])))
        if a.odo_scale:
            pcs = sorted({piece(k) for k in ks[1:]})
            for j in pcs:
                est_s.setdefault(j, est_s.get(j - 1, 1.0)); vals.insert(gtsam.symbol("s", j), np.array([est_s[j]]))
                if j > pcs[0]:
                    g.add(scale_rw_factor(gtsam.symbol("s", j - 1), gtsam.symbol("s", j), a.odo_scale))
            g.add(gtsam.PriorFactorVector(gtsam.symbol("s", pcs[0]), np.array([est_s[pcs[0]]]), gtsam.noiseModel.Isotropic.Sigma(1, 0.1)))
        for k in ks:
            vals.insert(X(k), gtsam.Pose3(est_T[k])); vals.insert(V(k), est_v[k]); vals.insert(B(k), est_b[k])
            if k > k0:
                pim = (imu_warm if kt[k] - kt[0] < a.warmup else imu).preintegrate(kt[k - 1], kt[k], est_b[k - 1])
                g.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim))
                if a.odo_sigma and a.odo_scale:
                    g.add(odo_scaled_factor(inv(odo[k - 1]) @ odo[k], X(k - 1), X(k), S_(k),
                                            gtsam.noiseModel.Diagonal.Sigmas(np.r_[a.odo_sigma[0] * np.ones(3), a.odo_sigma[1] * np.ones(3)])))
                elif a.odo_sigma:   # v4's dense short-term tracking: local shape and scale; loose in rotation so its drift can be undone
                    st_ = trust.get(k, a.odo_sigma[1] * np.sqrt(3)) / np.sqrt(3) if a.odo_trust else a.odo_loose if a.odo_loose and cur_toe is not None else a.odo_sigma[1]
                    g.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), gtsam.Pose3(inv(odo[k - 1]) @ odo[k]),
                                                   gtsam.noiseModel.Diagonal.Sigmas(np.r_[a.odo_sigma[0] * np.ones(3), st_ * np.ones(3)])))
            for c in (0, 1) if EXT else ():
                vals.insert(Cs(k, c), gtsam.Pose3(est_T[k]).compose(gB[c]).compose(gtsam.Pose3(est_D[c, seg(k)], np.zeros(3))))
                g.add(gtsam.CustomFactor(CAM_TIE, [X(k), Ds(c, seg(k)), Cs(k, c)], cam_tie(c)))
        for (c, s), D in est_D.items():   # empty without --ext_segments
            vals.insert(Ds(c, s), D)
            g.add(gtsam.PriorFactorRot3(Ds(c, s), gtsam.Rot3(), gtsam.noiseModel.Isotropic.Sigma(3, np.radians(a.ext_sigma))))
            if s:
                g.add(gtsam.BetweenFactorRot3(Ds(c, s - 1), Ds(c, s), gtsam.Rot3(),
                                              gtsam.noiseModel.Isotropic.Sigma(3, np.radians(a.ext_seg_sigma))))
        for ti, obs in lm_obs.items():
            for k, c, f in obs:
                z = gtsam.Point2(*kfs[k]["v"][c]["qpts"][f])
                g.add(gtsam.GenericProjectionFactorCal3_S2(z, NOISE_PX, Cs(k, c), L(ti), gK[c]) if EXT else
                      gtsam.GenericProjectionFactorCal3_S2(z, NOISE_PX, X(k), L(ti), gK[c], gBk.get((k, c), gB[c])))
            vals.insert(L(ti), gtsam.Point3(*lm_X[ti]))
        n_lm = len(lm_obs)
        p = gtsam.LevenbergMarquardtParams(); p.setMaxIterations(a.iters); p.setRelativeErrorTol(a.lm_rtol)
        try:
            opt = gtsam.LevenbergMarquardtOptimizer(g, vals, p)
            if os.environ.get("WBA_ERRS"):   # diagnosis: starting error by factor type
                errs = {}
                for fi in range(g.size()):
                    f = g.at(fi); errs[type(f).__name__] = errs.get(type(f).__name__, 0) + f.error(vals)
                print("  start error by factor:", {k_: f"{v_:.3g}" for k_, v_ in errs.items()}, flush=True)
            TM["build"] = time.time() - t_win - sum(TM.values())
            e0, r = g.error(vals), opt.optimize()
            TM["solve"] = time.time() - t_win - sum(TM.values())
            if a.span <= 0:
                print(f"  solve: error {e0:.4g} -> {opt.error():.4g} in {opt.iterations()} of {a.iters} iterations", flush=True)
            for k in ks:
                est_T[k] = r.atPose3(X(k)).matrix(); est_v[k] = r.atVector(V(k)); est_b[k] = r.atConstantBias(B(k))
            TCW.clear()
            IT = opt.iterations()
            if a.lm_keep:
                for ti, ob in lm_obs.items():
                    k_ = ob[0][0]
                    lm_keep[find(tracks[ti][0])] = (k_, (inv(est_T[k_]) @ np.r_[np.asarray(r.atPoint3(L(ti))), 1])[:3])
            for cs in est_D:
                est_D[cs] = r.atRot3(Ds(*cs))
            for j in (pcs if a.odo_scale else ()):
                est_s[j] = r.atVector(gtsam.symbol("s", j))[0]
            if EXT:
                print("  camera rotation corrections (deg) per segment: " + " | ".join(
                    f"cam{c} " + " ".join(f"{np.degrees(np.linalg.norm(est_D[c, s].ypr())):.2f}" for s in range(EXT)) for c in (0, 1)), flush=True)
        except RuntimeError as e:
            print(f"  window at {w_end - kt[0]:.0f}s failed: {e}", flush=True)
            r = None
            break
    for k in ks:
        first_T.setdefault(k, est_T[k])
    if a.toe_online and r is not None:
        t_ = time.time(); toe_measure(list(range(toe_done + 1, last + 1)), lm_obs, r); TM["toe"] = time.time() - t_
        toe_done = last
        if a.toe_kf and kt[last] - kt[0] >= a.toe_online and len(toe_rows) - toe_kf[3] >= 300:   # rows since the last update
            toe_kf_update(np.array(toe_rows[toe_kf[3]:]).reshape(-1, 6), kt[last]); toe_kf[3] = len(toe_rows)
            if cur_toe is not None or np.sqrt(toe_kf[1]) < a.toe_kf[1]:   # once on, stereo stays on and follows the state
                cur_toe = toe_kf[0]
                Tbl[1] = Tbc[1] @ toe_T(cur_toe); gB[1] = gtsam.Pose3(Tbl[1])
        d = np.array(toe_rows).reshape(-1, 6)
        d = d[d[:, 0] >= kt[last] - a.toe_mem] if a.toe_mem else d
        if not a.toe_kf and kt[last] - kt[0] >= a.toe_online and len(d) >= 300 and (t_ := toe_fit(d)) is not None:
            cur_toe = t_
            Tbl[1] = Tbc[1] @ toe_T(cur_toe); gB[1] = gtsam.Pose3(Tbl[1])   # the next windows project cam1 with it
    n_lc = 0
    if a.online_loops and r is not None:
        for ti in lm_obs:
            Xw = np.asarray(r.atPoint3(L(ti)))
            for k, c, f in lm_obs[ti]:
                lm_at[k, c, f] = inv(est_T[k])[:3] @ np.r_[Xw, 1]
        t_ = time.time(); n_lc = close_loops(list(range(lc_done + 1, last + 1))); TM["loops"] = time.time() - t_
        lc_done = last
    # one solver thread: a window starts once its data exists and the previous one is done
    t_ready = max(w_end, wins[-1][0] if wins else -np.inf) + time.time() - t_win
    if os.environ.get("WBA_TIMES"):
        print("  times " + " ".join(f"{k} {v:.2f}" for k, v in TM.items()) + f" total {time.time() - t_win:.2f} s, {IT} iterations, {len(ks)} kfs, {len(lm_obs)} lms, {g.size() if 'g' in dir() else 0} factors", flush=True)
    Cs_ = [est_T[k] @ inv(odo[k]) for k in ks if kt[k] >= kt[last] - a.anchor]
    C = np.eye(4); C[:3, :3] = Rot.from_matrix([c[:3, :3] for c in Cs_]).mean().as_matrix(); C[:3, 3] = np.mean([c[:3, 3] for c in Cs_], 0)
    # --live_scale: the window's scale of Basalt's motion (its keyframe path over Basalt's), for the stretch after `last`
    sc = sum(np.linalg.norm(est_T[k][:3, 3] - est_T[k - 1][:3, 3]) for k in ks[1:]) / \
        max(sum(np.linalg.norm(odo[k][:3, 3] - odo[k - 1][:3, 3]) for k in ks[1:]), 1e-9) if a.live_scale else 1.0
    wins.append((t_ready, w_end, C, est_T[last], odo[last], sc))
    n_win += 1
    bg, ba = np.asarray(est_b[last].gyroscope()), np.asarray(est_b[last].accelerometer())
    print(f"window {n_win} t={w_end - kt[0]:.0f}s kfs {len(ks)} lm {n_lm} gyro bias {np.round(bg * 1e4, 1)}e-4 accel bias {np.round(ba, 3)} "
          f"{f'loops +{n_lc} ({len(lc_edges)}) ' if a.online_loops else ''}{f'toe {cur_toe if cur_toe is None else round(cur_toe, 3)} ' if a.toe_online else ''}{f'(kf {toe_kf[0]:.3f}+-{np.sqrt(toe_kf[1]):.3f}) ' if a.toe_kf else ''}{f'scale {est_s[max(est_s)]:.3f} ' if a.odo_scale and est_s else ''}({time.time() - t_run:.0f}s)", flush=True)
    if last >= n - 1:
        break
    w_end += a.every
    if a.causal and not os.environ.get("WBA_NOSKIP"):   # behind: the newest window end the solver can start on (data up to it exists); WBA_NOSKIP: diagnosis, every window
        w_end = max(w_end, kt[0] + a.every * np.floor((t_ready - kt[0]) / a.every))

np.savez(a.out + ".states.npz", t=kt, T=np.array([est_T[k] for k in range(n)]), v=np.array([est_v[k] for k in range(n)]),
         b=np.array([np.r_[est_b[k].accelerometer(), est_b[k].gyroscope()] for k in range(n)]))   # last window's states, for --init
if a.span <= 0 and r is not None:   # the pass's landmarks: 3D points for revisit.py's PnP
    obs = [o for ti in lm_obs for o in lm_obs[ti]]
    np.savez(a.out + ".lms.npz", obs=np.array(obs, int).reshape(-1, 3),
             X=np.array([r.atPoint3(L(ti)) for ti in lm_obs for _ in lm_obs[ti]]).reshape(-1, 3))
# ---- per-frame output, each frame riding on its keyframe ----
if a.loops_inplace and db["loops"]:   # windows start from pre-loop odometry, so v4's revisit corrections would be lost
    from loop_closure import LoopCloser  # noqa: E402
    for E in (est_T, first_T):
        lc = LoopCloser({}, {})
        if a.loop_rot_sigma:   # PnP loop rotations can be degrees off; the windows already fix heading
            import loop_closure  # noqa: E402
            loop_closure.LOOP = gtsam.noiseModel.Diagonal.Sigmas(np.r_[a.loop_rot_sigma * np.ones(3), 0.02 * np.ones(3)])
        lc.kfs, lc.loops = [dict(i=k["i"], T=E[ki]) for ki, k in enumerate(kfs)], list(db["loops"])
        C = lc.optimise()
        print(f"loops: {len(lc.loops)} kept, {lc.stats['outliers_dropped']} dropped", flush=True)
        E.update(C)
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
if a.causal:   # each frame: its own VIO pose, carried on the newest window ready by its timestamp (before the first: VIO alone)
    t_ready = np.array([w[0] for w in wins])
    lag = t_ready - np.array([w[1] for w in wins])
    rows = []
    for row in odo_f:
        Tq = np.eye(4)
        Tq[:3, :3] = Rot.from_quat(row[4:8]).as_matrix(); Tq[:3, 3] = row[1:4]
        w = int(np.searchsorted(t_ready, row[0] * 1e-9, side="right")) - 1
        if w >= 0 and a.live_scale:   # the newest keyframe's estimate, then Basalt's motion since it at the window's scale
            D = inv(wins[w][4]) @ Tq; D[:3, 3] *= wins[w][5]
            Tc = wins[w][3] @ D
        else:
            Tc = (wins[w][2] if w >= 0 else np.eye(4)) @ Tq
        rows.append([row[0], *Tc[:3, 3], *Rot.from_matrix(Tc[:3, :3]).as_quat()])
    np.savetxt(a.out + ".causal", np.array(rows), fmt="%.0f" + " %.6f" * 3 + " %.9f" * 4)
    print(f"wrote {a.out}.causal: {len(wins)} windows, result {np.median(lag):.1f} s (median) / {lag.max():.1f} s (max) "
          f"after the window's end; solver busy {(time.time() - t_run) / (kt[-1] - kt[0]) * 100:.0f}% of the walk", flush=True)
