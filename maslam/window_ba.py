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
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):   # one thread per pool worker (--jobs of them): a thread per
    os.environ.setdefault(_v, "1")                              # core in each worker overloaded the 48-core Linux server
import cv2
import gtsam
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot, Slerp
from gtsam.symbol_shorthand import B, L, V, X

from imu import DEFAULT_NOISE, IMUHandler

ap = argparse.ArgumentParser()
ap.add_argument("run", help="v4 output .txt with .loopdb.pkl and .odo beside it")
ap.add_argument("seq")
ap.add_argument("--out", required=True)
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
ap.add_argument("--imu_rect", action="store_true")
ap.add_argument("--calib")
ap.add_argument("--gyro_mat", help="3x3 gyro response correction G (.npy): the gyro reads (I+G)^-1 w; per device from pGT, analysis/gyro_cal_diag.py")
ap.add_argument("--span", type=float, default=240.0)
ap.add_argument("--every", type=float, default=30.0)
ap.add_argument("--offsets", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256], help="keyframe gaps matched")
ap.add_argument("--iters", type=int, default=15)
ap.add_argument("--local", type=float, default=0, help="local windows (ORB-SLAM local mapping): only keyframes of the newest this many s "
                "are variables; older ones in the span stay at their estimate, and their observations of the same landmarks "
                "enter as fixed-camera factors; every --full_every-th window is a full re-solve of the span (0 = all full)")
ap.add_argument("--full_every", type=int, default=4, help="--local: one full window per this many")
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
ap.add_argument("--gbrw", type=float, default=DEFAULT_NOISE[3], help="gyro bias random walk (rad/s/sqrt(s))")
ap.add_argument("--bg_oracle", help="DIAGNOSIS ONLY (GT walks): file of t bx by bz, GT-implied gyro bias (gyro_bias_check.py); "
                "every window keyframe's gyro bias is pinned to it")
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
ap.add_argument("--lk", action="store_true", help="SIFT positions patch-aligned to their track's oldest view (sift_refine.py's "
                "<SIFT cache>.lk.pkl); same matches and tracks")
ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="processes for SIFT and matching (the result does not depend on it)")
ap.add_argument("--cross", action="store_true", help="also match cam0 of each earlier keyframe with cam1 of the newer one and "
                "the reverse at the same offsets (the cams are 75 deg apart: a head turn shows one camera's scene to the other); "
                "visloc-rs: without them sequence_5_11 loses 7.9 CP")
ap.add_argument("--guided", action="store_true", help="match each keyframe pair inside the epipolar band of Basalt's relative "
                "pose (2 + 0.1 px per keyframe of offset, at most 6 px; rotation-only below 5 cm), mutual best with ratio 0.8 among "
                "the band's candidates and SIFT L2 < 300, optical axes within 75 deg; no essential-matrix RANSAC (visloc-rs's "
                "lamaria_batch_ba.py). Gives up matching independent of the odometry")
ap.add_argument("--consistent", action="store_true", help="track building refuses a match that would put two observations of "
                "one image (keyframe, camera) into one track, instead of dropping the whole conflicting track later (~38%% of "
                "observations on R_04/R_07 sat in conflicting tracks); matches join in keyframe order, short offsets first")
ap.add_argument("--verify", choices=["ransac", "prosac", "gpu"], default="ransac", help="essential-matrix check of each keyframe pair: "
                "OpenCV RANSAC, or USAC PROSAC on the ratio-sorted matches (~9x faster; R_04 inlier sets differ from RANSAC's "
                "as much as RANSAC capped at 200 iterations does), or gpu: fastslam/gpu_match.py, batched on MPS with the "
                "rotation from the keyframes' VIO poses (R_04: 19x faster, inlier sets within OpenCV's own run-to-run spread)")
ap.add_argument("--min_obs", type=int, default=3, help="shortest track kept (views)")
ap.add_argument("--max_lm", type=int, default=150, help="new landmarks per keyframe (subsampled tracks)")
ap.add_argument("--stereo", type=float, default=0, help="also match cam0 with cam1 in each keyframe, kept within this many px "
                "of the factory epipolar line (0 = off): the 2-camera baseline gives the solve metric scale without acceleration")
ap.add_argument("--stereo_keep", action="store_true", help="--causal: tracks with a cam0-cam1 pair in one keyframe skip the "
                "per-keyframe landmark cap and count from 2 views (only ~2%% of window landmarks carry stereo without it)")
ap.add_argument("--stereo_guided", type=float, default=0, help="--stereo: match cam0-cam1 only among pairs within --stereo px of "
                "the epipolar line and 0.3-zmax m deep, mutual best with ratio 0.8 there, SIFT distance below this (0 = whole-image "
                "ratio test); the cams are 75 deg apart, so the whole-image test keeps ~7 near pairs per keyframe")
ap.add_argument("--focal_online", type=float, default=0, help="each window estimates one focal length per camera (Cal3f, "
                "principal point fixed) with a prior at the factory value of this relative sigma (0 = off); the LaMAria paper reports "
                "~0.1%% temperature drift and the trajectory moves 20-40%% ATE per 0.1%% (dev focal sweep)")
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
ap.add_argument("--lc_time", action="store_true", help="--online_loops: loop strides and --lc_min_gap count 2 Hz keyframes "
                "(scaled by the keyframe rate), so a 4 Hz run tries loops as often and as far back in time as a 2 Hz one; "
                "without it 4 Hz tries twice per second and accepts revisits 16 s apart instead of 32 s")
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
ap.add_argument("--toe_oracle", type=float, default=None, help="DIAGNOSIS ONLY: --toe_online keeps its timing (stereo joins "
                "when the toe is first measured) but uses this toe (deg, from GT: scratchpad gttoe.py) instead of the measurement")
ap.add_argument("--toe_mem", type=float, default=0, help="--toe_online: measure from the last this many seconds (0 = all so far)")
ap.add_argument("--lc_vlad", help="--online_loops: VLAD vocabulary (vlad.py, from training walks only); each new keyframe is "
                "also tried against its --lc_topk most similar older keyframes by appearance, not only the nearest by the "
                "drifting estimate")
ap.add_argument("--lc_topk", type=int, default=5)
ap.add_argument("--lc_kernel", type=float, default=1.0, help="--online_loops: Cauchy width of the loop edge factors in "
                "sigmas (0: plain Gaussian); at 1 an edge measuring 5 sigma of real drift weighs 1/26")
ap.add_argument("--lc_oracle", help="DIAGNOSIS ONLY (GT walks whose GT is in our IMU frame, R_01-R_10): the loop edges found "
                "stay the same, but each takes the GT relative pose of its two keyframes from this TUM file instead of PnP's")
ap.add_argument("--no_odo", action="store_true", help="no Basalt odometry link: Basalt's steps already contain the IMU the "
                "window preintegrates itself, so the link counts it twice")
ap.add_argument("--marg_prior", action="store_true", help="--causal: the window's first keyframe gets the previous window's "
                "marginal of its dropped past (Schur complement of the dropped states and of the landmarks only they see; "
                "landmarks still in view drop their old observations, as OKVIS) instead of a hard 1e-4 prior")
ap.add_argument("--gba", type=float, default=0, help="--causal: every this many s of walk, once a loop edge has joined since "
                "the last one, a full BA over all keyframes so far on a second solver thread; its result moves the trajectory "
                "when it is ready (0 = off); one more over the whole walk at the end for the final output if the walk has a "
                "loop edge. Without a loop it only repeats the windows' factors over fewer landmarks, and loses to them")
ap.add_argument("--gba_lm", type=int, default=0, help="--gba: landmarks per keyframe (the longest tracks; 0 = --max_lm, as the windows)")
ap.add_argument("--gba_iters", type=int, default=30, help="--gba: LM iterations (10 left the 1200-keyframe solves unconverged)")
ap.add_argument("--gba_full", action="store_true", help="offline: after the last window, one batch over the whole walk with every "
                "track (no per-keyframe cap), no Basalt odo links, and drop passes at 10 px then 3 px; written as <out>.gbafull "
                "next to the windows' output (option B of results/debate.md)")
ap.add_argument("--live_scale", action="store_true", help="--causal: carry the live pose from the newest keyframe with "
                "Basalt's motion scaled by the window's own scale of it (keyframe path length ratio), not Basalt's scale")
ap.add_argument("--revisits", help="second pass: revisit matches (revisit.py's .revisits.npz) join the tracks; start it "
                "from revisit.py's loop-corrected trajectory (--init), or the revisit observations fail the checks")
a = ap.parse_args()
if a.no_odo:
    a.odo_sigma = None
assert not (a.marg_prior or a.gba) or a.causal, "--marg_prior and --gba are online (--causal) options"
assert not a.local or not (a.ext_segments or a.focal_online or a.odo_scale or a.marg_prior), "--local: plain windows only"
if a.verify == "gpu":   # fastslam/gpu_match.py: keyframe matching and loop checks on the GPU
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../fastslam")); import gpu_match, torch
    _gen = torch.Generator().manual_seed(0)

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
NOISE = DEFAULT_NOISE[:2] + (a.abrw, a.gbrw)
imu = IMUHandler(f"{base}/imu_rect.txt" if a.imu_rect else f"{base}/imu.txt", noise=NOISE)
imu.t = imu.t - cal[0] * 1e-3
# shortcut: a step from 10x to 1x at --warmup s, not visloc-rs's decay; upgrade if warm-up helps on the dev walks
imu_warm = IMUHandler(f"{base}/imu_rect.txt" if a.imu_rect else f"{base}/imu.txt", noise=NOISE[:3] + (10 * NOISE[3],))
imu_warm.t = imu.t
if a.gyro_mat:   # SLAM Dunk's gyro response term, as a fixed per-device calibration
    for h in (imu, imu_warm): h.gyro = h.gyro @ (np.eye(3) + np.load(a.gyro_mat)).T
inv = np.linalg.inv
TOE_AX = np.cross([0, 0, 1.0], inv(inv(Tbc[0]) @ Tbc[1])[:3, 3]); TOE_AX /= np.linalg.norm(TOE_AX)


def toe_T(deg):   # cam1 rotated about the toe-in axis (normal to the baseline and its optical axis)
    return np.block([[cv2.Rodrigues(TOE_AX * np.radians(deg))[0], np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])


if a.toe:   # the glasses' frame flexes per walk; same rotation as analysis/stereo_depth.py's TOE_FIX
    Tbc[1] = Tbc[1] @ toe_T(a.toe)

# ---- SIFT on each keyframe's two images (cached next to the run; from window_sift.py) ----
class _U8Loader(pickle.Unpickler):   # a sift_u8 cache keeps its descriptors uint8 in RAM (16 GB -> 4 GB of float32 on a 47 min walk); f32() at each use
    def find_class(self, m, n):
        if (m, n) == ("builtins", "getattr"):   # sift_u8.U8 pickles as getattr(ndarray, "astype")(d, float32): skip the cast
            return lambda o, k: (lambda d, t: d) if (o is np.ndarray and k == "astype") else getattr(o, k)
        return super().find_class(m, n)


def f32(d):   # descriptors as the float32 they were before the uint8 cache (same values: SIFT's are whole numbers 0..255)
    return d.astype(np.float32, copy=False)


def fork_pool():   # OpenCV's thread pool does not survive a fork on the Air (12-01: SIFT workers hung 13 h at 0 CPU): fork with one thread
    nt = cv2.getNumThreads(); cv2.setNumThreads(1)
    pool = mp.get_context("fork").Pool(a.jobs)
    cv2.setNumThreads(nt)   # the main process keeps its threads
    return pool


if a.sift:
    fcache = a.run + f".sift{a.sift}c{a.contrast}.pkl"
    try:
        feats = _U8Loader(open(fcache, "rb")).load()
    except FileNotFoundError:
        t0 = time.time()
        names = {c: np.loadtxt(f"{base}/camstamp_cam{c}.txt", dtype=str)[10:] for c in (0, 1)}   # v4's frame list (it skips the first 10)

        def sift_kf(k):
            sift, f = cv2.SIFT_create(a.sift, contrastThreshold=a.contrast), {}
            for c in (0, 1):
                assert abs(float(names[c][k["i"], 0]) - k["t"]) < 0.02, "keyframe index does not match the image list"
                kp, d = sift.detectAndCompute(cv2.imread(f"{base}/{a.seq}/aria/cam{c}/data/{names[c][k['i'], 1]}", cv2.IMREAD_GRAYSCALE), None)
                if d is not None and np.array_equal(d, u := d.astype(np.uint8)):
                    d = u   # 12-02: uint8 from the worker on. As float32 a 48 min walk (sequence_3_10) held 17.7 GB here and filled the Air's disk with swap
                f[c] = dict(qpts=np.float32([p.pt for p in kp]), qdesc=d if d is not None else np.zeros((0, 128), np.float32))
            return f
        with fork_pool() as pool:
            feats = pool.map(sift_kf, kfs, chunksize=4)
        from sift_u8 import conv; pickle.dump(conv(feats), open(fcache, "wb"))   # descriptors as uint8 on disk (a quarter of the size)
        feats = _U8Loader(open(fcache, "rb")).load()   # and in RAM
        print(f"SIFT: {np.mean([len(f[0]['qpts']) for f in feats]):.0f} per image, {time.time() - t0:.0f}s", flush=True)
    for k, f in zip(kfs, feats):
        k["v"] = f
    if a.lk:   # sift_refine.py needs the match cache first, so the matches stay those of SIFT's own positions
        for k, q in zip(kfs, pickle.load(open(fcache + ".lk.pkl", "rb"))):
            k["v"] = {c: dict(k["v"][c], qpts=q[c]) for c in (0, 1)}

# ---- matches across keyframes, verified by an essential matrix (independent of the odometry) ----
t0 = time.time()
bf = cv2.BFMatcher(cv2.NORM_L2 if a.sift else cv2.NORM_HAMMING)
parent = {}


def find(x):
    while parent.get(x, x) != x:
        parent[x] = parent.get(parent[x], parent[x])
        x = parent[x]
    return x


imgs = {}   # --consistent: root -> the (keyframe, camera) images its track sees


def union(p, q):
    rp, rq = find(p), find(q)
    if rp != rq:
        if a.consistent:
            ip, iq = imgs.get(rp, {rp[:2]}), imgs.get(rq, {rq[:2]})
            if ip & iq:   # both tracks see one image: the match is wrong for at least one of them
                return
            imgs.pop(rp, None); imgs.pop(rq, None)
            big, small = (ip, iq) if len(ip) >= len(iq) else (iq, ip)
            big |= small; imgs[min(rp, rq)] = big
        parent[max(rp, rq)] = min(rp, rq)


def components():
    """tracks: connected components of the match graph with >= min_obs views, none seeing the same image twice"""
    groups = {}
    for node in set(parent) | set(parent.values()):   # a set's root has no entry of its own, only its children do
        groups.setdefault(find(node), []).append(node)
    return [sorted(v) for v in groups.values() if len(v) >= a.min_obs and len({(k, c) for k, c, _ in v}) == len(v)]


cache = a.run + (f".sift{a.sift}c{a.contrast}m{a.min_obs}" if a.sift else "") + f".tracks{'_'.join(map(str, a.offsets))}" \
    + (f"s{a.stereo:g}" if a.stereo else "") + (f"t{a.toe:g}" if a.toe and a.stereo else "") + (f"z{a.stereo_zmax:g}" if a.stereo_zmax and a.stereo else "") \
    + (f"g{a.stereo_guided:g}" if a.stereo_guided and a.stereo else "") + ("p" if a.verify == "prosac" else "gpu" if a.verify == "gpu" else "") + ("x" if a.cross else "") + ("G" if a.guided else "") \
    + (".edges" if a.causal else "") + ".r.pkl"   # (APFS is case-insensitive: suffixes must differ beyond case) depends only on the run, features, offsets and stereo; .r: with each set's root
T01 = inv(Tbc[0]) @ Tbc[1]   # cam1 -> cam0: X0 = R X1 + t
E01 = np.cross(np.eye(3), T01[:3, 3]) @ T01[:3, :3]   # [t]x R: x0^T E x1 = 0 in normalised coordinates


def stereo_guided(v0, v1):
    """--stereo_guided: [(cam0 feature, cam1 feature)] mutual best SIFT pairs among those on each other's epipolar line
    (Sampson < --stereo px) at 0.3-zmax m, ratio 0.8 against the other candidates on the line, distance < --stereo_guided"""
    x0 = np.c_[v0["qpts"], np.ones(len(v0["qpts"]))] @ inv(Ks[0]).T; x1 = np.c_[v1["qpts"], np.ones(len(v1["qpts"]))] @ inv(Ks[1]).T
    l0, l1 = x1 @ E01.T, x0 @ E01
    den = l0[None, :, 0] ** 2 + l0[None, :, 1] ** 2 + l1[:, None, 0] ** 2 + l1[:, None, 1] ** 2
    i, j = np.nonzero(np.sqrt((x0 @ E01 @ x1.T) ** 2 / den) * Ks[0][0, 0] < a.stereo)
    Xh = cv2.triangulatePoints(np.eye(3, 4), inv(T01)[:3], x0[i, :2].T, x1[j, :2].T); z = Xh[2] / Xh[3]
    ok = (z > 0.3) & (z < (a.stereo_zmax or np.inf)); i, j = i[ok], j[ok]
    D = np.full((len(x0), len(x1)), np.inf)
    d0, d1 = v0["qdesc"].astype(np.float64), v1["qdesc"].astype(np.float64)
    D[i, j] = np.sqrt(np.maximum((d0[i] ** 2).sum(1) + (d1[j] ** 2).sum(1) - 2 * (d0[i] * d1[j]).sum(1), 0))
    b0, b1, out = D.argmin(1), D.argmin(0), []
    for q in np.nonzero(D.min(1) < a.stereo_guided)[0]:
        t = b0[q]
        if b1[t] != q:
            continue
        r_, c_ = np.sort(D[q][np.isfinite(D[q])]), np.sort(D[:, t][np.isfinite(D[:, t])])
        if (len(r_) < 2 or r_[0] < 0.8 * r_[1]) and (len(c_) < 2 or c_[0] < 0.8 * c_[1]):
            out.append((int(q), int(t)))
    return out
def edge_nodes(i, j, c, fi, fj):
    """the two (keyframe, camera, feature) nodes an edge pair joins: c 0/1 same camera, -1 stereo in keyframe j,
    2 + ci (--cross) camera ci in keyframe i with the other camera in keyframe j"""
    if c < 0:
        return (j, 0, fi), (j, 1, fj)
    return ((i, c, fi), (j, c, fj)) if c < 2 else ((i, c - 2, fi), (j, 3 - c, fj))


def guided_pairs(i, ci, j, cj, tau):
    """--guided: [(feature in i, feature in j)] for camera ci of keyframe i and cj of keyframe j, inside the epipolar band
    (tau px) of Basalt's relative pose; mutual best with ratio 0.8 among the band's candidates, SIFT L2 < 300"""
    vi, vj = kfs[i]["v"].get(ci), kfs[j]["v"].get(cj)
    if vi is None or vj is None or len(vi["qdesc"]) < 2 or len(vj["qdesc"]) < 2:
        return []
    Twi, Twj = kfs[i]["T"] @ Tbc[ci], kfs[j]["T"] @ Tbc[cj]
    if Twi[:3, 2] @ Twj[:3, 2] < np.cos(np.radians(75)):   # optical axes too far apart to share the scene
        return []
    Tij = inv(Twi) @ Twj   # camera j -> camera i: X_i = R X_j + t
    R, t = Tij[:3, :3], Tij[:3, 3]
    xi = np.c_[vi["qpts"], np.ones(len(vi["qpts"]))] @ inv(Ks[ci]).T; xj = np.c_[vj["qpts"], np.ones(len(vj["qpts"]))] @ inv(Ks[cj]).T
    f = Ks[cj][0, 0]   # distances in image j, as visloc-rs (one-sided, not Sampson: Sampson's band is ~sqrt(2) wider)
    if np.linalg.norm(t) < 0.05:   # nearly pure rotation: the band is around i's point rotated into j
        pi_ = xi @ R; pi_ = pi_[:, :2] / pi_[:, 2:3]
        dist = np.linalg.norm(pi_[:, None] - xj[None, :, :2], axis=2) * f
    else:
        E = np.cross(np.eye(3), t) @ R   # x_i^T E x_j = 0
        lj = xi @ E   # epipolar line in image j of each feature of i
        dist = np.abs(lj @ xj.T) / np.maximum(np.hypot(lj[:, 0], lj[:, 1]), 1e-12)[:, None] * f
    ii, jj = np.nonzero(dist < tau)
    if not len(ii):
        return []
    D = np.full(dist.shape, np.inf)
    di, dj = vi["qdesc"].astype(np.float64), vj["qdesc"].astype(np.float64)
    D[ii, jj] = np.sqrt(np.maximum((di[ii] ** 2).sum(1) + (dj[jj] ** 2).sum(1) - 2 * (di[ii] * dj[jj]).sum(1), 0))
    bi, bj, out = D.argmin(1), D.argmin(0), []
    for q in np.nonzero(D.min(0) < 300)[0]:   # features of j
        p_ = bj[q]
        if bi[p_] != q:
            continue
        col, row = np.sort(D[:, q][np.isfinite(D[:, q])]), np.sort(D[p_][np.isfinite(D[p_])])
        if (len(col) < 2 or col[0] < 0.8 * col[1]) and (len(row) < 2 or row[0] < 0.8 * row[1]):
            out.append((int(p_), int(q)))
    return out


def ratio_matches(q, t):
    """[(query, train)] passing the 0.8 ratio test, in query order, and their distance ratios: bf.knnMatch(k=2)'s matches
    from one BLAS product (3x faster; identical on 640 R_04 pairs)"""
    q, t = f32(q), f32(t)
    d2 = (q * q).sum(1)[:, None] + (t * t).sum(1)[None] - 2 * q @ t.T
    i2 = np.argpartition(d2, 1, axis=1)[:, :2]   # column 0: nearest, 1: second
    dd = np.sqrt(np.maximum(np.take_along_axis(d2, i2, 1), 0))
    qi = np.nonzero(dd[:, 0] < 0.8 * dd[:, 1])[0]
    return [(int(x), int(i2[x, 0])) for x in qi], dd[qi, 0] / dd[qi, 1]


try:
    tracks, n_pairs = pickle.load(open(cache, "rb"))
except FileNotFoundError:
    n_pairs = n_stereo = 0

    def match_kf(j):
        """keyframe j against the earlier keyframes at the offsets: [(i, c, its inlier (feature in i, feature in j) pairs)]"""
        cv2.setRNGSeed(j)   # RANSAC's samples depend on the keyframe only, not on the process that matched it
        if a.guided:
            out = []
            for d in a.offsets:
                i = j - d
                if i < 0:
                    break
                for ci, cj in ((0, 0), (1, 1)) + (((0, 1), (1, 0)) if a.cross else ()):
                    pr = guided_pairs(i, ci, j, cj, min(2.0 + 0.2 * (kfs[j]["t"] - kfs[i]["t"]), 6.0))   # 2 + 0.1 px per 0.5 s
                    if pr:
                        out.append((i, ci if ci == cj else 2 + ci, pr))
            return out
        out = []
        for d in a.offsets:
            i = j - d
            if i < 0:
                break
            for c in (0, 1):
                vi, vj = kfs[i]["v"].get(c), kfs[j]["v"].get(c)
                if vi is None or vj is None or len(vi["qdesc"]) < 20 or len(vj["qdesc"]) < 20:
                    continue
                good, ratio = ratio_matches(vj["qdesc"], vi["qdesc"])
                if len(good) < 15:
                    continue
                pj = np.float64([vj["qpts"][q] for q, _ in good]); pi = np.float64([vi["qpts"][t] for _, t in good])
                if a.verify == "prosac":   # PROSAC samples the best ratios first; inliers back in query order
                    o = np.argsort(ratio, kind="stable")
                    E, inl = cv2.findEssentialMat(pi[o], pj[o], Ks[c], cv2.USAC_PROSAC, 0.999, 1.0)
                    inl = None if inl is None else inl[np.argsort(o)]
                else:
                    E, inl = cv2.findEssentialMat(pi, pj, Ks[c], cv2.RANSAC, 0.999, 1.0)
                if E is None or inl is None or inl.sum() < 15:
                    continue
                out.append((i, c, [(t, q) for (q, t), ok in zip(good, inl.ravel()) if ok]))
            for ci in (0, 1) if a.cross else ():   # (i, ci) with (j, 1 - ci): normalised coordinates, the two cams' intrinsics differ
                vi, vj = kfs[i]["v"].get(ci), kfs[j]["v"].get(1 - ci)
                if vi is None or vj is None or len(vi["qdesc"]) < 20 or len(vj["qdesc"]) < 20:
                    continue
                good = ratio_matches(vj["qdesc"], vi["qdesc"])[0]
                if len(good) < 15:
                    continue
                ni = cv2.undistortPoints(np.float64([vi["qpts"][t] for _, t in good])[:, None], Ks[ci], None)[:, 0]
                nj = cv2.undistortPoints(np.float64([vj["qpts"][q] for q, _ in good])[:, None], Ks[1 - ci], None)[:, 0]
                E, inl = cv2.findEssentialMat(ni, nj, np.eye(3), cv2.RANSAC, 0.999, 1.0 / Ks[1 - ci][0, 0])
                if E is None or inl is None or inl.sum() < 15:
                    continue
                out.append((i, 2 + ci, [(t, q) for (q, t), ok in zip(good, inl.ravel()) if ok]))
        return out
    if a.verify == "gpu":
        assert not (a.guided or a.cross), "--verify gpu: plain same-camera pairs only"
        def _gpu_res():
            for j0 in range(0, n, 8):   # 8 keyframes x 18 offsets x 2 cams per batch of pairs
                r = gpu_match.match_keyframes(kfs, range(j0, min(j0 + 8, n)), a.offsets, Ks, Tbc, _gen)
                yield from (r[j] for j in range(j0, min(j0 + 8, n)))
        res_iter = _gpu_res()
    else:
        pool = fork_pool()
        res_iter = pool.imap(match_kf, range(n), chunksize=4)
    edges = []   # --causal: [(i, c, pairs)] per keyframe j, stereo as (j, -1, pairs); unions replayed per window
    for j, res in enumerate(res_iter):   # unions in the serial order; components do not depend on it
        edges.append([])
        for i, c, pairs in res:
            if a.causal:
                edges[j].append((i, c, pairs))
            for fi, fj in pairs if not a.causal else ():
                union(*edge_nodes(i, j, c, fi, fj))
            n_pairs += 1
        v0, v1 = kfs[j]["v"].get(0), kfs[j]["v"].get(1)
        if a.stereo and a.stereo_guided and v0 is not None and v1 is not None and len(v0["qdesc"]) >= 20 and len(v1["qdesc"]) >= 20:
            st_pairs = stereo_guided(v0, v1)
            n_stereo += len(st_pairs)
            if a.causal:
                edges[j].append((j, -1, st_pairs))
            for f0, f1 in st_pairs if not a.causal else ():
                union((j, 0, f0), (j, 1, f1))
        elif a.stereo and v0 is not None and v1 is not None and len(v0["qdesc"]) >= 20 and len(v1["qdesc"]) >= 20:
            good = ratio_matches(v0["qdesc"], v1["qdesc"])[0]
            if good:
                x0 = np.c_[np.float64([v0["qpts"][q] for q, _ in good]), np.ones(len(good))] @ inv(Ks[0]).T
                x1 = np.c_[np.float64([v1["qpts"][t] for _, t in good]), np.ones(len(good))] @ inv(Ks[1]).T
                l0, l1 = x1 @ E01.T, x0 @ E01   # epipolar lines in image 0 and image 1
                r = np.einsum("ij,ij->i", x0, l0)
                sampson = r ** 2 / (l0[:, 0] ** 2 + l0[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2)
                keep = np.sqrt(sampson) * Ks[0][0, 0] < a.stereo
                if a.stereo_zmax:   # depth in cam0 from the pair (normalised coordinates, cam1 -> cam0 = T01)
                    Xh = cv2.triangulatePoints(np.eye(3, 4), inv(T01)[:3], x0[:, :2].T, x1[:, :2].T)
                    z = Xh[2] / Xh[3]
                    keep &= (z > 0.3) & (z < a.stereo_zmax)
                st_pairs = [(q, t) for (q, t), ok in zip(good, keep) if ok]
                n_stereo += len(st_pairs)
                if a.causal:
                    edges[j].append((j, -1, st_pairs))
                for f0, f1 in st_pairs if not a.causal else ():
                    union((j, 0, f0), (j, 1, f1))
    None if a.verify == "gpu" else pool.close()
    tracks = edges if a.causal else components()
    print(f"stereo: {n_stereo} cam0-cam1 matches", flush=True)
    if a.cross and a.causal:
        print(f"cross-camera: {sum(c >= 2 for e in edges for _, c, _ in e)} keyframe pairs, "
              f"{sum(len(p) for e in edges for _, c, p in e if c >= 2)} matches", flush=True)
    pickle.dump((tracks, n_pairs), open(cache, "wb"))
if a.causal:   # tracks are rebuilt per window from these
    edges, tracks = tracks, []
    for e in edges:   # pairs as uint16 arrays: as lists of tuples sequence_3_3's 232 MB cache held 3.95 GB (12-03: swap filled the Air's disk)
        e[:] = [(i, c, np.asarray(p, np.uint16).reshape(-1, 2)) for i, c, p in e]
    parent, nodes_by_kf, replayed = {}, {}, -1


def replay(upto):
    """--causal: union the matches whose newer keyframe is <= upto, in keyframe order (only the past joins tracks)"""
    global replayed
    for j in range(replayed + 1, upto + 1):
        for i, c, pairs in edges[j]:
            if c < 0 and a.toe_online and cur_toe is None:   # stereo waits for the toe-in measurement
                continue
            for fi, fj in pairs.tolist():   # Python ints, as before the uint16 arrays
                p, q = edge_nodes(i, j, c, fi, fj)
                union(p, q)
                nodes_by_kf.setdefault(p[0], set()).add(p); nodes_by_kf.setdefault(q[0], set()).add(q)
    replayed = max(replayed, upto)


def window_tracks(ks, cap=None):
    """--causal: tracks of one window, from its keyframes' nodes, capped per keyframe (default --max_lm) like the full-walk tracks"""
    groups = {}
    for k in ks:
        for node in nodes_by_kf.get(k, ()):
            groups.setdefault(find(node), []).append(node)
    trs = [sorted(v) for v in groups.values() if len(v) >= (2 if a.stereo_keep and is_st(v) else a.min_obs)
           and len({(k, c) for k, c, _ in v}) == len(v)]
    by = {}
    for ti, tr in enumerate(trs):
        by.setdefault(tr[0][0], []).append(ti)
    keep_ = {ti for ts_ in by.values() for ti in sorted(ts_, key=lambda ti: -len(trs[ti]))[:cap or a.max_lm]}
    return trs, keep_ | ({ti for ti, tr in enumerate(trs) if is_st(tr)} if a.stereo_keep else set())


def is_st(obs):   # a keyframe sees it in both cameras
    return bool({k for k, c, _ in obs if c == 0} & {k for k, c, _ in obs if c == 1})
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
if os.environ.get("WBA_FSCALE"):   # diagnosis: model both cameras' focal length this factor off (sensitivity of the trajectory and of WBA_FOCAL)
    for c in (0, 1):
        Ks[c][:2, :2] *= float(os.environ["WBA_FSCALE"])
est_f = {}   # --focal_online: newest window's focal per camera (px)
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


CW_TIE = gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)   # --focal_online: CAM_TIE's 1e-6 stalls LM at the first windows' large start error


def CW(k, c):   # --focal_online: camera pose of keyframe k, camera c
    return gtsam.symbol("w", 2 * k + c)


def FK(c):   # --focal_online: camera c's focal (Cal3f)
    return gtsam.symbol("f", c)


def focal_prior(f0):
    def f(this, v, H):
        if H is not None:
            H[0] = np.eye(1)
        return np.array([v.atCal3f(this.keys()[0]).f() - f0])
    return f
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


def triangulate_many(obs_list, T):
    """[triangulate(obs, T) for obs in obs_list], vectorised: the same rows and the same per-landmark SVD (batched by track length)"""
    m = np.array([len(o) for o in obs_list]); flat = [o for obs in obs_list for o in obs]
    if not flat:
        return []
    kc = {}
    for i, (k, c, _) in enumerate(flat):
        kc.setdefault((k, c), []).append(i)
    P, Tc, uv, cc = np.empty((len(flat), 3, 4)), np.empty((len(flat), 3, 4)), np.empty((len(flat), 2)), np.empty(len(flat), int)
    for (k, c), ii in kc.items():
        Tcw = tcw(T, k, c); P[ii], Tc[ii], cc[ii] = Ks[c] @ Tcw[:3], Tcw[:3], c
        uv[ii] = kfs[k]["v"][c]["qpts"][[flat[i][2] for i in ii]]
    A = np.stack([uv[:, :1] * P[:, 2] - P[:, 0], uv[:, 1:] * P[:, 2] - P[:, 1]], 1)   # (n_obs, 2, 4), rows as triangulate()
    start = np.r_[0, np.cumsum(m)]; Xh = np.empty((len(m), 4))
    for L_ in np.unique(m):
        sel = np.nonzero(m == L_)[0]
        rows = A[start[sel][:, None] + np.arange(L_)].reshape(len(sel), 2 * L_, 4)
        Xh[sel] = np.linalg.svd(rows)[2][:, -1]
    ok = np.abs(Xh[:, 3]) >= 1e-9
    Xw = Xh[:, :3] / np.where(ok, Xh[:, 3], 1)[:, None]
    lm = np.repeat(np.arange(len(m)), m)
    pc = np.einsum("nab,nb->na", Tc[:, :, :3], Xw[lm]) + Tc[:, :, 3]
    KK = np.stack([Ks[0], Ks[1]])[cc]
    pr = np.einsum("nab,nb->na", KK, pc)
    with np.errstate(divide="ignore", invalid="ignore"):
        good = (pc[:, 2] >= 0.3) & (pc[:, 2] <= 150) & (np.linalg.norm(pr[:, :2] / pc[:, 2:] - uv, axis=1) <= a.tri_px)   # in_view()
    ok &= np.logical_and.reduceat(good, start[:-1])
    return [Xw[i] if ok[i] else None for i in range(len(m))]


LC_RATE = max(1, round(0.5 / np.median(np.diff(kt)))) if a.lc_time else 1   # keyframes per 2 Hz keyframe
LC_STEP, LC_GAP = 2 * LC_RATE, a.lc_min_gap * LC_RATE   # --online_loops: candidate stride, minimum revisit gap (keyframes)
lm_keep = {}   # --lm_keep: track root -> (anchor keyframe, landmark in its body frame)
lm_at, lc_edges = {}, []   # --online_loops: (k, c, f) -> landmark in keyframe k's body frame; edges
if a.lc_vlad:
    from vlad import encode as vlad_encode
    VOCAB = np.load(a.lc_vlad)
    VL = np.zeros((n, 2 * VOCAB.size), np.float32)   # keyframe -> its two cameras' VLAD, filled in keyframe order
vl_done = [-1]


def vlad_upto(k):
    """--lc_vlad: VLAD of every keyframe up to k (each from its own images only, so causal)"""
    for j in range(vl_done[0] + 1, k + 1):
        VL[j] = np.r_[[vlad_encode(f32(kfs[j]["v"][c]["qdesc"]) if kfs[j]["v"].get(c) is not None else np.zeros((0, 128), np.float32), VOCAB)
                       for c in (0, 1)]].ravel()
    vl_done[0] = max(vl_done[0], k)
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
        good = [m for m, m2 in (p for p in bf.knnMatch(f32(v0["qdesc"]), f32(v1["qdesc"]), k=2) if len(p) == 2)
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
    for m in bf.match(f32(fb["qdesc"]), f32(fa["qdesc"])):
        best_a[m.queryIdx] = m.trainIdx
    m = np.array([(i, m0.trainIdx) for i, (m0, m1) in enumerate(bf.knnMatch(f32(fa["qdesc"]), f32(fb["qdesc"]), k=2))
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
    if a.lc_oracle:
        rel = inv(gt_pose(kt[k3])) @ gt_pose(kt[k2])
    return k3, k2, rel


if a.lc_oracle:
    _g = np.loadtxt(a.lc_oracle)
    _gs = Slerp(_g[:, 0], Rot.from_quat(_g[:, 4:8]))


if a.bg_oracle:
    _bo = np.loadtxt(a.bg_oracle)
def gt_pose(t):   # --lc_oracle: GT body pose at time t (s), interpolated
    T_ = np.eye(4); T_[:3, :3] = _gs(t).as_matrix(); T_[:3, 3] = [np.interp(t, _g[:, 0], _g[:, i]) for i in (1, 2, 3)]
    return T_


def lc_noise():   # loop edge factor: 0.29 deg / 0.1 m, Cauchy --lc_kernel (0: none)
    base = gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.full(3, 0.005), np.full(3, 0.1)])
    return gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(a.lc_kernel), base) if a.lc_kernel else base


def close_loops(new):
    """new keyframes against the nearest older ones; any new edge: pose graph over keyframes 0..newest, all edges so far"""
    n_before, quads = len(lc_edges), []
    for kb in new[::LC_STEP]:
        old = np.arange(0, kb - LC_GAP, LC_STEP)
        if not len(old):
            continue
        d = np.linalg.norm(np.array([est_T[k][:2, 3] for k in old]) - est_T[kb][:2, 3], axis=1)
        cand = old[np.argsort(d)[:a.lc_cands]][np.sort(d)[:a.lc_cands] < a.lc_dist].tolist()
        if a.lc_vlad:   # by appearance too: found however far the estimate has drifted (the checks below still apply)
            vlad_upto(kb)
            sim = VL[0:kb - a.lc_min_gap:2] @ VL[kb]   # rows = old, without a copy
            cand = list(dict.fromkeys(cand + old[np.argsort(-sim)[:a.lc_topk]].tolist()))
        for ka in cand:
            for ca in (0, 1):
                for cb in (0, 1):
                    if (est_T[ka] @ Tbl[ca])[:3, 2] @ (est_T[kb] @ Tbl[cb])[:3, 2] < np.cos(np.radians(60)):
                        continue
                    if a.verify == "gpu":   # batched below, in this order
                        quads.append((ka, ca, kb, cb)); continue
                    m = lc_verify(ka, ca, kb, cb)
                    if m is None:
                        continue
                    for e in (lc_edge(ka, ca, m[:, 0], kb, cb, m[:, 1]), lc_edge(kb, cb, m[:, 1], ka, ca, m[:, 0])):
                        lc_edges.extend([e] if e is not None else [])
    if quads:   # --verify gpu: every candidate pair of this call through gpu_match.verify_loops at once
        ms = gpu_match.verify_loops([(kfs[ka]["v"][ca], kfs[kb]["v"][cb], Ks[ca], Ks[cb],
                                      (est_T[kb] @ Tbl[cb])[:3, :3].T @ (est_T[ka] @ Tbl[ca])[:3, :3]) for ka, ca, kb, cb in quads], _gen)
        for (ka, ca, kb, cb), m in zip(quads, ms):
            if m is not None:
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
    loop = lc_noise()
    for k3, k2, rel in lc_edges:
        g.add(gtsam.BetweenFactorPose3(X(k3), X(k2), gtsam.Pose3(rel), loop))
    res = gtsam.LevenbergMarquardtOptimizer(g, vals, gtsam.LevenbergMarquardtParams()).optimize()
    for k in range(top + 1):   # velocities turn with their keyframe; landmarks are body-local, so they ride along
        Tn = res.atPose3(X(k)).matrix()
        est_v[k] = Tn[:3, :3] @ est_T[k][:3, :3].T @ est_v[k]
        est_T[k] = Tn
    return len(lc_edges) - n_before


_dead_opts = []   # optimizers whose optimize() threw: kept alive (GTSAM 4.3.0 segfaults freeing them, 12-04)
cur_prior, prev_win, n_hard = None, None, 0   # --marg_prior: (k0, pose cov, velocity cov, bias cov, k0's rotation when
                                              # marginalised); the last window's (graph, result, keyframes, landmarks); fallbacks


def past_values(r_, keys):
    vals = gtsam.Values()
    for key in keys:
        ch = chr(gtsam.Symbol(key).chr())
        if ch == "x":
            vals.insert(key, r_.atPose3(key))
        elif ch == "v":
            vals.insert(key, r_.atVector(key))
        elif ch == "b":
            vals.insert(key, r_.atConstantBias(key))
        else:
            vals.insert(key, gtsam.Point3(*r_.atPoint3(key)))
    return vals


def marg_prior(k0):
    """--marg_prior: keyframe k0's pose, velocity and bias marginals from the previous window's factors on the past this
    window drops (its prior, IMU and odo steps up to k0, landmarks seen only before k0); landmarks still in view lose
    their old observations instead (OKVIS). Block-diagonal with each block doubled: never more confident than the joint."""
    g_, r_, ks_, lmo_ = prev_win
    drop = [k for k in ks_ if k < k0]
    if not drop or k0 not in ks_:
        return None
    D = {s_(k) for k in drop for s_ in (X, V, B)}
    S = {X(k0), V(k0), B(k0)}
    for Lo in ({L(ti) for ti, obs in lmo_.items() if all(o[0] < k0 for o in obs)}, set()):   # without landmarks if that fails
        sub, used = gtsam.NonlinearFactorGraph(), set()
        for i in range(g_.size()):
            fk = set(g_.at(i).keys())
            if fk <= D | S | Lo and fk & (D | Lo):
                sub.add(g_.at(i)); used |= fk
        if not S <= used:
            return None
        try:
            M = gtsam.Marginals(sub, past_values(r_, used))
            return (k0, 2 * M.marginalCovariance(X(k0)), 2 * M.marginalCovariance(V(k0)), 2 * M.marginalCovariance(B(k0)),
                    r_.atPose3(X(k0)).rotation().matrix())
        except RuntimeError:
            continue
    return None


gba_next, gba_busy, gba_pending, n_gba, gba_lc = a.gba, -np.inf, None, 0, 0   # --gba: walk time of the next run, its
                                                                              # thread's clock; loop edges it last saw


def global_ba(top, full=False):
    """--gba: one LM solve over keyframes 0..top with the window's factor types: IMU (and odo) steps, the --gba_lm longest
    tracks per keyframe, the loop edges so far. full (--gba_full): every track, no odo steps, then drop passes at 10 and
    3 px. None if it fails."""
    ks_g = list(range(top + 1)); kset_g = set(ks_g)
    TCW.clear()
    trs, keep_g = window_tracks(ks_g, 10 ** 9 if full else a.gba_lm)
    lm = {}   # landmark -> (observations, initial point)
    for ti in keep_g:
        obs = [o for o in trs[ti] if o[0] in kset_g]
        Xw = triangulate(obs, est_T) if len(obs) >= a.min_obs else None
        if Xw is not None:
            lm[ti] = (obs, Xw)
    st = {k: (est_T[k], est_v[k], est_b[k]) for k in ks_g}
    for thr in (None, 10.0, 3.0) if full else (None,):
        if thr is not None:   # final3's pass: observations further off than thr px leave, then solve again from the result
            n_obs = sum(len(o) for o, _ in lm.values())
            for ti in list(lm):
                Xw = r.atPoint3(L(ti)); ok = []
                for k, c, f in lm[ti][0]:
                    try:
                        uv = gtsam.PinholeCameraCal3_S2(r.atPose3(X(k)).compose(gBk.get((k, c), gB[c])), gK[c]).project(Xw)
                        ok += [(k, c, f)] if np.linalg.norm(np.asarray(uv) - kfs[k]["v"][c]["qpts"][f]) <= thr else []
                    except Exception:   # behind the camera
                        pass
                if len(ok) < 2:
                    del lm[ti]
                else:
                    lm[ti] = (ok, np.asarray(Xw))
            st = {k: (r.atPose3(X(k)).matrix(), r.atVector(V(k)), r.atConstantBias(B(k))) for k in ks_g}
            print(f"  global BA: dropped {n_obs - sum(len(o) for o, _ in lm.values())} observations over {thr:g} px", flush=True)
        r = global_solve(ks_g, lm, st, top, full)
        if r is None:
            return None
    return {k: (r.atPose3(X(k)).matrix(), r.atVector(V(k)), r.atConstantBias(B(k))) for k in ks_g}


def global_solve(ks_g, lm, st, top, full):
    t_ = time.time()
    g, vals = gtsam.NonlinearFactorGraph(), gtsam.Values()
    est_T, est_v, est_b = ({k: v[i] for k, v in st.items()} for i in range(3))   # this solve's start
    g.add(gtsam.PriorFactorPose3(X(0), gtsam.Pose3(est_T[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
    g.add(gtsam.PriorFactorVector(V(0), est_v[0], gtsam.noiseModel.Isotropic.Sigma(3, 0.1)))
    g.add(gtsam.PriorFactorConstantBias(B(0), est_b[0], gtsam.noiseModel.Diagonal.Sigmas(np.r_[0.05 * np.ones(3), 0.005 * np.ones(3)])))
    for k in ks_g:
        vals.insert(X(k), gtsam.Pose3(est_T[k])); vals.insert(V(k), est_v[k]); vals.insert(B(k), est_b[k])
        if k:
            pim = (imu_warm if kt[k] - kt[0] < a.warmup else imu).preintegrate(kt[k - 1], kt[k], est_b[k - 1])
            g.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim))
            if a.odo_sigma and not full:
                g.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), gtsam.Pose3(inv(odo[k - 1]) @ odo[k]),
                                               gtsam.noiseModel.Diagonal.Sigmas(np.r_[a.odo_sigma[0] * np.ones(3), a.odo_sigma[1] * np.ones(3)])))
    n_l = 0
    for ti, (obs, Xw) in lm.items():
        for k, c, f in obs:
            g.add(gtsam.GenericProjectionFactorCal3_S2(gtsam.Point2(*kfs[k]["v"][c]["qpts"][f]), NOISE_PX, X(k), L(ti), gK[c], gBk.get((k, c), gB[c])))
        vals.insert(L(ti), gtsam.Point3(*Xw)); n_l += 1
    loop = lc_noise()
    for k3, k2, rel in lc_edges:
        if k3 <= top and k2 <= top:
            g.add(gtsam.BetweenFactorPose3(X(k3), X(k2), gtsam.Pose3(rel), loop))
    p = gtsam.LevenbergMarquardtParams(); p.setMaxIterations(a.gba_iters); p.setRelativeErrorTol(a.lm_rtol)
    try:
        opt = gtsam.LevenbergMarquardtOptimizer(g, vals, p); r = opt.optimize()
    except RuntimeError as e:
        print(f"  global BA to keyframe {top} failed: {e}", flush=True)
        return None
    print(f"  global BA over {top + 1} keyframes, {n_l} landmarks, {g.size()} factors, {len(lc_edges)} loop edges: error "
          f"{g.error(vals):.4g} -> {g.error(r):.4g} in {opt.iterations()} of {a.gba_iters} iterations, {time.time() - t_:.0f} s", flush=True)
    return r


def gba_apply(res):
    """keyframes up to the global BA's newest take its states; newer ones move rigidly with that newest one (as a loop
    closure moves them); landmarks are body-local, so they ride along"""
    top = max(res)
    Cc = res[top][0] @ inv(est_T[top])
    for k in list(est_T):
        if k <= top:
            est_T[k], est_v[k], est_b[k] = res[k]
        else:
            est_T[k] = Cc @ est_T[k]; est_v[k] = Cc[:3, :3] @ est_v[k]
    TCW.clear()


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
    if gba_pending is not None and max(w_end, wins[-1][0] if wins else -np.inf) >= gba_pending[0]:   # ready by this window's start
        gba_apply(gba_pending[1]); gba_pending = None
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
    local_now = a.local > 0 and n_win % a.full_every != 0 and kt[ks[-1]] - kt[ks[0]] > a.local
    ks_var = [k for k in ks if kt[k] >= w_end - a.local] if local_now else ks
    var_set = set(ks_var)
    t_win = time.time(); TM = {}; IT = 0   # WBA_TIMES: per-window stage times (diagnosis), LM iterations
    TCW.clear()
    if a.marg_prior and prev_win is not None and ks[0] > prev_win[2][0] and (cur_prior is None or cur_prior[0] != ks[0]):
        cur_prior = marg_prior(ks[0])
        n_hard += cur_prior is None
    if a.causal:
        replay(last)
        tracks, keep = window_tracks(ks)
    TM["tracks"] = time.time() - t_win
    lm_obs, lm_X = {}, {}   # landmark -> observations used, initial point
    cand = []   # (track, observations, carried point or None to triangulate), in track order so lm_obs keeps its order
    for ti in keep:
        obs = [o for o in tracks[ti] if o[0] in kset and (not a.band or o[0] - tracks[ti][0][0] <= a.band)]
        if len(obs) < (2 if a.stereo_keep and is_st(obs) else a.min_obs) or not any(o[0] in var_set for o in obs):
            continue
        kept = lm_keep.get(find(tracks[ti][0])) if a.lm_keep else None
        Xw = None
        if kept is not None:
            Xw = (est_T[kept[0]] @ np.r_[kept[1], 1])[:3]
            Xw = Xw if in_view(obs, est_T, Xw) else None
        cand.append((ti, obs, Xw))
    tri = iter(triangulate_many([obs for _, obs, Xw in cand if Xw is None], est_T) if not os.environ.get("WBA_TRI_LOOP") else
               [triangulate(obs, est_T) for _, obs, Xw in cand if Xw is None])   # WBA_TRI_LOOP: the per-landmark original (check)
    for ti, obs, Xw in cand:
        Xw = next(tri) if Xw is None else Xw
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
        k0 = ks_var[0]
        if cur_prior is not None and cur_prior[0] == k0:   # --marg_prior: the dropped past's marginal, at the current estimate
            Rc = est_T[k0][:3, :3] @ cur_prior[4].T   # velocity covariance is in the world frame: turn it with any move since
            g.add(gtsam.PriorFactorPose3(X(k0), gtsam.Pose3(est_T[k0]), gtsam.noiseModel.Gaussian.Covariance(cur_prior[1])))
            g.add(gtsam.PriorFactorVector(V(k0), est_v[k0], gtsam.noiseModel.Gaussian.Covariance(Rc @ cur_prior[2] @ Rc.T)))
            g.add(gtsam.PriorFactorConstantBias(B(k0), est_b[k0], gtsam.noiseModel.Gaussian.Covariance(cur_prior[3])))
            if os.environ.get("WBA_PRIOR"):   # diagnosis: the marginal prior's std (rotation deg, position m, velocity m/s, gyro bias)
                sd = np.sqrt(np.diag(cur_prior[1]))
                print(f"  prior on kf {k0}: rot {np.degrees(sd[:3]).round(3)} deg pos {sd[3:].round(3)} m vel "
                      f"{np.sqrt(np.diag(cur_prior[2])).round(3)} m/s gyro bias {np.sqrt(np.diag(cur_prior[3]))[3:].round(5)}", flush=True)
        else:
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
        for k in ks_var:
            vals.insert(X(k), gtsam.Pose3(est_T[k])); vals.insert(V(k), est_v[k]); vals.insert(B(k), est_b[k])
            if a.bg_oracle:
                g.add(gtsam.PriorFactorConstantBias(B(k), gtsam.imuBias.ConstantBias(est_b[k].accelerometer(), np.array([np.interp(kt[k], _bo[:, 0], _bo[:, i]) for i in (1, 2, 3)])),
                                                    gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.full(3, 1e3), np.full(3, 1e-6)])))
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
        if a.focal_online:   # camera poses tied to the body, so the projection factor can take the focal as a variable
            for c in (0, 1):
                f0 = Ks[c][0, 0]
                vals.insert(FK(c), gtsam.Cal3f(est_f.get(c, f0), Ks[c][0, 2], Ks[c][1, 2]))
                g.add(gtsam.CustomFactor(gtsam.noiseModel.Isotropic.Sigma(1, a.focal_online * f0), [FK(c)], focal_prior(f0)))
            for k in {k for obs in lm_obs.values() for k, _, _ in obs}:
                for c in (0, 1):
                    vals.insert(CW(k, c), gtsam.Pose3(est_T[k]).compose(gBk.get((k, c), gB[c])))
                    g.add(gtsam.BetweenFactorPose3(X(k), CW(k, c), gBk.get((k, c), gB[c]), CW_TIE))
        for ti, obs in lm_obs.items():
            for k, c, f in obs:
                z = gtsam.Point2(*kfs[k]["v"][c]["qpts"][f])
                if a.focal_online:   # GeneralSFMFactor stalls LM on a point behind its camera (GenericProjectionFactor does not): skip those
                    if (inv(est_T[k] @ gBk.get((k, c), gB[c]).matrix()) @ np.r_[lm_X[ti], 1])[2] > 0.05:
                        g.add(gtsam.GeneralSFMFactor2Cal3f(z, NOISE_PX, CW(k, c), L(ti), FK(c)))
                    continue
                if k not in var_set:   # --local: a fixed keyframe's view constrains the landmark only
                    g.add(gtsam.TriangulationFactorCal3_S2(gtsam.PinholeCameraCal3_S2(gtsam.Pose3(est_T[k]).compose(gBk.get((k, c), gB[c])), gK[c]),
                                                           z, NOISE_PX, L(ti)))
                    continue
                g.add(gtsam.GenericProjectionFactorCal3_S2(z, NOISE_PX, Cs(k, c), L(ti), gK[c]) if EXT else
                      gtsam.GenericProjectionFactorCal3_S2(z, NOISE_PX, X(k), L(ti), gK[c], gBk.get((k, c), gB[c])))
            vals.insert(L(ti), gtsam.Point3(*lm_X[ti]))
        n_lm = len(lm_obs)
        if os.environ.get("WBA_STEREO"):   # diagnosis: landmarks seen by both cameras of one keyframe (the only stereo baseline in the window)
            st_lm = [ti for ti, obs in lm_obs.items() if len({k for k, c, _ in obs if c == 0} & {k for k, c, _ in obs if c == 1})]
            raw = sum(len(pr) for k in ks for i_, c_, pr in edges[k] if c_ < 0) if a.causal else 0
            print(f"  stereo: {len(st_lm)} of {n_lm} landmarks ({len(st_lm) / max(len(ks), 1):.1f} per kf), {raw} raw cam0-cam1 matches in the window "
                  f"({raw / max(len(ks), 1):.1f} per kf); toe {cur_toe}", flush=True)
        p = gtsam.LevenbergMarquardtParams(); p.setMaxIterations(a.iters); p.setRelativeErrorTol(a.lm_rtol)
        try:
            opt = gtsam.LevenbergMarquardtOptimizer(g, vals, p)
            if os.environ.get("WBA_ERRS"):   # diagnosis: starting error by factor type
                errs = {}
                for fi in range(g.size()):
                    f = g.at(fi); errs[type(f).__name__] = errs.get(type(f).__name__, 0) + f.error(vals)
                print("  start error by factor:", {k_: f"{v_:.3g}" for k_, v_ in errs.items()}, flush=True)
            TM["build"] = time.time() - t_win - sum(TM.values())
            if os.environ.get("WBA_GPUBA", "").isdigit() and n_win == int(os.environ["WBA_GPUBA"]):   # prototype check: GPU BA on this exact graph
                import importlib.util as _iu
                _sp = _iu.spec_from_file_location("gpuba", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../fastslam/gpuba.py"))
                _gb = _iu.module_from_spec(_sp); _sp.loader.exec_module(_gb)
                _lk = list(lm_obs); _li = {t_: i for i, t_ in enumerate(_lk)}; _ki = {k: i for i, k in enumerate(ks)}
                _ob = [(_ki[k], _li[ti], kfs[k]["v"][c]["qpts"][f], Ks[c], gBk.get((k, c), gB[c]).matrix()) for ti, obs in lm_obs.items() for k, c, f in obs]
                _va = (np.array([o[0] for o in _ob]), np.array([o[1] for o in _ob]), np.array([o[2] for o in _ob], float),
                       np.array([o[3] for o in _ob]), np.array([o[4] for o in _ob]), a.px)
                _gb.check_jacobians(g, vals, _va + (ks, [L(t_) for t_ in _lk]), X)
                _t = time.time(); _rg = gtsam.LevenbergMarquardtOptimizer(g, vals, p).optimize()
                print(f"  GTSAM: final error {g.error(_rg):.6g}, {time.time() - _t:.2f} s", flush=True)
                for _dev in os.environ.get("WBA_GPUBA_DEV", "cpu mps").split():
                    _sw = _gb.solve_window_mix if _dev == "mix" else lambda *x_, **y_: _gb.solve_window(*x_[:11], _dev, **y_)
                    _rv, _e, _it, _s = _sw(g, vals, ks, X, V, B, L, [L(t_) for t_ in _lk], _va, a.iters, a.lm_rtol,
                                           log=lambda s_: print(s_, flush=True))
                    _dp = max(np.linalg.norm(_rv.atPose3(X(k)).translation() - _rg.atPose3(X(k)).translation()) for k in ks)
                    print(f"  gpuba[{_dev}] vs GTSAM: max keyframe position difference {_dp * 100:.2f} cm, error {_e:.6g} vs {g.error(_rg):.6g}", flush=True)
                if os.environ.get("WBA_GPUBA_EXIT"):
                    raise SystemExit(0)
            if os.environ.get("WBA_GPUBA") == "all" and (not local_now or os.environ.get("WBA_GPUBA_DEV") == "mix"):   # every window solved by fastslam/gpuba.py instead of GTSAM's LM
                if "_gb" not in globals():
                    import importlib.util as _iu
                    _sp = _iu.spec_from_file_location("gpuba", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../fastslam/gpuba.py"))
                    _gb = _iu.module_from_spec(_sp); _sp.loader.exec_module(_gb)
                _lk = list(lm_obs); _li = {t_: i for i, t_ in enumerate(_lk)}
                _fx = sorted({k for obs in lm_obs.values() for k, _, _ in obs} - var_set)   # --local: fixed keyframes, after the variables
                _ki = {k: i for i, k in enumerate(ks_var + _fx)}
                _fix = (np.stack([est_T[k][:3, :3] for k in _fx]), np.stack([est_T[k][:3, 3] for k in _fx])) if _fx else None
                _ob = [(_ki[k], _li[ti], kfs[k]["v"][c]["qpts"][f], Ks[c], gBk.get((k, c), gB[c]).matrix()) for ti, obs in lm_obs.items() for k, c, f in obs]
                _va = (np.array([o[0] for o in _ob]), np.array([o[1] for o in _ob]), np.array([o[2] for o in _ob], float),
                       np.array([o[3] for o in _ob]), np.array([o[4] for o in _ob]), a.px)
                e0 = g.error(vals)
                _dv = os.environ.get("WBA_GPUBA_DEV", "mps")
                r, _e, _it, _ = (_gb.solve_window_mix(g, vals, ks_var, X, V, B, L, [L(t_) for t_ in _lk], _va, a.iters, a.lm_rtol, log=lambda s_: None, fixed=_fix)
                                 if _dv == "mix" else _gb.solve_window(g, vals, ks, X, V, B, L, [L(t_) for t_ in _lk], _va, a.iters, a.lm_rtol,
                                                                       _dv, log=lambda s_: None))
                opt = type("GpuOpt", (), {"error": lambda self: _e, "iterations": lambda self: _it})()
                if os.environ.get("WBA_GPUBA_CMP"):   # check: GTSAM's LM on the same graph (local windows: TriangulationFactors)
                    _rg = gtsam.LevenbergMarquardtOptimizer(g, vals, p).optimize()
                    _dp = max(np.linalg.norm(_rg.atPose3(X(k)).translation() - r.atPose3(X(k)).translation()) for k in ks_var)
                    print(f"  cmp {'local' if local_now else 'full'} {len(ks_var)} var / {len(_fx)} fixed kfs: GPU error {_e:.6g}, "
                          f"GTSAM {g.error(_rg):.6g}, max kf position diff {_dp * 100:.2f} cm", flush=True)
            else:
                e0 = g.error(vals)
                try:
                    r = opt.optimize()
                except RuntimeError as e_:   # 12-04 sequence_2_3: "Leftover keys after elimination" at window 66, and the failed optimizer's
                    _dead_opts.append(opt)   # destructor then segfaulted (~IndexedJunctionTreeCache, GTSAM 4.3.0): it is kept, never freed
                    print(f"  window solve failed ({str(e_).splitlines()[-1]}): solved again with a fresh optimizer", flush=True)
                    opt = gtsam.LevenbergMarquardtOptimizer(g, vals, p); r = opt.optimize()
            TM["solve"] = time.time() - t_win - sum(TM.values())
            if a.span <= 0 or os.environ.get("WBA_ERRS"):
                print(f"  solve: error {e0:.4g} -> {opt.error():.4g} in {opt.iterations()} of {a.iters} iterations", flush=True)
            for k in ks_var:
                est_T[k] = r.atPose3(X(k)).matrix(); est_v[k] = r.atVector(V(k)); est_b[k] = r.atConstantBias(B(k))
            if a.focal_online:
                est_f.update({c: r.atCal3f(FK(c)).f() for c in (0, 1)})
            TCW.clear()
            if os.environ.get("WBA_FOCAL"):   # diagnosis: per camera, focal scale error the solved window leaves as radial residual (newest 32 s / all)
                out = []
                for c in (0, 1):
                    for newest in (True, False):
                        num = den = 0.0
                        for ti, obs in lm_obs.items():
                            Xw = np.r_[np.asarray(r.atPoint3(L(ti))), 1]
                            for k, c_, f in obs:
                                if c_ != c or (newest and kt[k] < kt[last] - 32):
                                    continue
                                Pc = (inv(est_T[k] @ Tbl[c]) @ Xw)[:3]
                                if Pc[2] < 0.3:
                                    continue
                                d = Ks[c][:2, :2] @ (Pc[:2] / Pc[2])   # predicted pixel minus principal point
                                res = kfs[k]["v"][c]["qpts"][f] - (d + Ks[c][:2, 2])
                                if res @ res < 9:
                                    num += res @ d; den += d @ d
                        out.append(num / max(den, 1e-9) * 100)
                print(f"  focal err % cam0 newest {out[0]:+.3f} all {out[1]:+.3f} | cam1 newest {out[2]:+.3f} all {out[3]:+.3f}", flush=True)
            IT = opt.iterations()
            prev_win = (g, r, ks, lm_obs)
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
                print("  same, as IMU<-camera rotations in the IMU frame (rotvec deg, compare calib .npy / gyro_cal_diag.py): " + " | ".join(
                    f"cam{c} seg{s} " + str(np.round(np.degrees(Rot.from_matrix(gB[c].rotation().matrix() @ est_D[c, s].matrix() @ gB[c].rotation().matrix().T).as_rotvec()), 3).tolist())
                    for c in (0, 1) for s in range(EXT)), flush=True)
        except RuntimeError as e:
            print(f"  window at {w_end - kt[0]:.0f}s failed: {e}", flush=True)
            if "opt" in dir():
                _dead_opts.append(opt)   # see the retry above: a failed optimizer must not be freed
            if os.environ.get("WBA_DIAG"):   # diagnosis: which window keys no factor touches, and what touches the first keyframes
                gk = {k_ for i_ in range(g.size()) for k_ in g.at(i_).keys()}
                lone = [gtsam.DefaultKeyFormatter(k_) for k_ in vals.keys() if k_ not in gk]
                print(f"  diag: k0 {k0} ks_var {ks_var[:3]}..{ks_var[-1]} ({len(ks_var)}) ks {ks[:3]}..{ks[-1]} ({len(ks)}) local {local_now} "
                      f"keys without a factor {lone[:10]} ({len(lone)}) factors {g.size()} values {vals.size()}", flush=True)
                for k_ in ks_var[:3]:
                    print(f"  diag: X({k_}) factors " + str(sorted({type(g.at(i_)).__name__ for i_ in range(g.size()) if X(k_) in g.at(i_).keys()})), flush=True)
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
            cur_toe = t_ if a.toe_oracle is None else a.toe_oracle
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
    if a.gba and gba_pending is None and kt[last] - kt[0] >= gba_next and t_ready >= gba_busy and len(lc_edges) > gba_lc:
        gba_lc = len(lc_edges)
        t_ = time.time(); res_g = global_ba(last); dur = time.time() - t_   # its own thread: not on the window clock
        gba_busy, gba_next = t_ready + dur, kt[last] - kt[0] + a.gba
        gba_pending = (gba_busy, res_g) if res_g is not None else None
        n_gba += 1
    bg, ba = np.asarray(est_b[last].gyroscope()), np.asarray(est_b[last].accelerometer())
    print(f"window {n_win} t={w_end - kt[0]:.0f}s kfs {len(ks)} lm {n_lm} gyro bias {np.round(bg * 1e4, 1)}e-4 accel bias {np.round(ba, 3)} "
          f"{f'loops +{n_lc} ({len(lc_edges)}) ' if a.online_loops else ''}{f'toe {cur_toe if cur_toe is None else round(cur_toe, 3)} ' if a.toe_online else ''}{f'(kf {toe_kf[0]:.3f}+-{np.sqrt(toe_kf[1]):.3f}) ' if a.toe_kf else ''}{f'scale {est_s[max(est_s)]:.3f} ' if a.odo_scale and est_s else ''}{f'focal {(est_f[0] / Ks[0][0, 0] - 1) * 100:+.3f}% {(est_f[1] / Ks[1][0, 0] - 1) * 100:+.3f}% ' if est_f else ''}({time.time() - t_run:.0f}s)", flush=True)
    if last >= n - 1:
        break
    w_end += a.every
    if a.causal and not os.environ.get("WBA_NOSKIP"):   # behind: the newest window end the solver can start on (data up to it exists); WBA_NOSKIP: diagnosis, every window
        w_end = max(w_end, kt[0] + a.every * np.floor((t_ready - kt[0]) / a.every))

if a.marg_prior:
    print(f"marginal priors: hard prior used {n_hard} times after the first window filled", flush=True)
if a.gba:   # offline: the final output (.txt) gets one global BA over the whole walk; .first and .causal keep what was live
    print(f"global BA ran {n_gba} times while walking; {len(lc_edges)} loop edges", flush=True)
    res_g = global_ba(n - 1) if lc_edges else None
    if res_g is not None:
        gba_apply(res_g)
res_full = global_ba(n - 1, full=True) if a.gba_full else None   # after the windows' states are final; they are not changed
os.chdir(os.path.expanduser("~"))   # 12-02: an SSD drop revokes the cwd, and np.loadtxt below calls os.getcwd() (lost sequence_3_4 after 237 windows)
while not os.path.isdir(os.path.dirname(a.out)):   # the SSD is away for some seconds during a drop: wait for it instead of losing the solve
    time.sleep(5)
np.savez(a.out + ".states.npz", t=kt, T=np.array([est_T[k] for k in range(n)]), v=np.array([est_v[k] for k in range(n)]),
         b=np.array([np.r_[est_b[k].accelerometer(), est_b[k].gyroscope()] for k in range(n)]),   # last window's states, for --init
         lc_k=np.array([e[:2] for e in lc_edges], int).reshape(-1, 2), lc_T=np.array([e[2] for e in lc_edges]).reshape(-1, 4, 4))   # loop edges (diagnosis)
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
outs = [("", est_T), (".first", first_T)] + ([(".gbafull", {k: v[0] for k, v in res_full.items()})] if res_full else [])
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
