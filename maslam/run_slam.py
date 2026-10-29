"""MapAnything-VI-SLAM main loop (reconstructed 2026-07-09 after file loss;
validated against the known R_11 300-kf result before reuse).

Pipeline: sliding-window MapAnything metric poses -> camera->body conjugation ->
window-consistency gate -> robust BetweenFactors + CombinedImuFactors in iSAM2,
IMU-predicted initial guesses, rebuild-on-failure, optional spatial-memory loop
closure. Output: official LaMAria format (ns timestamps, 8 columns).
"""
import argparse
import json
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from frontend import MapAnythingFrontend, rel_pose
from imu import IMUHandler
from backend import VIBackend

ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="R_11_5cp")
ap.add_argument("--data_root", default="/home/hari/lamaria/data/training")
ap.add_argument("--out", default="/home/hari/lamaria/phase1/R_11_maslam.txt")
ap.add_argument("--max_kf", type=int, default=0)
ap.add_argument("--raw_metric", action="store_true")
ap.add_argument("--loop", action="store_true")
ap.add_argument("--anchor", default="", help="georef json -> enable LiDAR map anchoring")
ap.add_argument("--dense", action="store_true", help="dense point-to-plane refinement of adjacent rel poses")
ap.add_argument("--pix", action="store_true", help="independent-pixel PnP factors (SuperPoint+LightGlue)")
ap.add_argument("--no_vz", action="store_true", help="disable pedestrian zero-vz prior (platform sequences)")
ap.add_argument("--kf_adaptive", action="store_true", help="motion-adaptive keyframing (gyro-based; fewer kf when slow)")
ap.add_argument("--baro", action="store_true", help="barometer altitude z-factors (needs baro.txt)")
ap.add_argument("--loopgeo", action="store_true", help="geometric loop closure: position-gated pointmap-ICP revisit factors")
ap.add_argument("--ckpt", default="", help="fine-tuned MapAnything state_dict to load")
ap.add_argument("--no_conjugation", action="store_true", help="treat model rel poses as ALREADY body-frame (frame-bug diagnostic: round-1 ckpts were trained vs body-frame GT without extrinsic)")
ap.add_argument("--factory_noise", action="store_true", help="IMU noise from aria_calibration.json (Kalibr factory values) instead of hand-set defaults")
ap.add_argument("--kf2", action="store_true", help="rotation-capped keyframing (12 deg/step) + baseline-scaled per-factor sigmas (rot 4 deg; trans downweighted below 0.4 m IMU-predicted baseline)")
ap.add_argument("--scan2map", action="store_true", help="continuous window-to-map ICP: register each window cloud against the fused map of past windows within 15 m; adds robust between-factors (drift suppression via re-observed structure)")
a = ap.parse_args()
NORMALIZE_SCALE = not a.raw_metric
base = f"{a.data_root}/{a.seq}"

# frames: subsample 2, keyframe every 5 subsampled frames (~2 Hz)
stamps = []
for line in open(f"{base}/camstamp_cam0.txt"):
    ts, name = line.split()
    stamps.append((float(ts), f"{base}/{a.seq}/aria/cam0/data/{name}"))
stamps = stamps[::2]
if a.kf_adaptive:
    # motion-adaptive: keyframe on accumulated rotation OR generous time cap.
    # Slow/rotation-only segments -> fewer noise-translation injections.
    _imu0 = np.loadtxt(f"{base}/imu.txt")
    _gt, _gy = _imu0[:, 0], np.linalg.norm(_imu0[:, 1:4], axis=1)
    _cum = np.concatenate([[0], np.cumsum(_gy[:-1] * np.diff(_gt))])  # rad
    _frame_rot = np.interp([st[0] for st in stamps], _gt, _cum)
    kf_idx = [0]
    for _i in range(1, len(stamps)):
        d_rot = _frame_rot[_i] - _frame_rot[kf_idx[-1]]
        d_t = stamps[_i][0] - stamps[kf_idx[-1]][0]
        if d_rot > np.radians(12) or d_t > 3.0 or (d_t > 0.5 and d_rot > np.radians(4)):
            kf_idx.append(_i)
    print(f"adaptive keyframing: {len(kf_idx)} kf (time-based would be {len(stamps)//5})", flush=True)
elif a.kf2:
    # rotation-capped: keep 0.5s cadence, but keyframe early when accumulated
    # rotation exceeds 12 deg (window coherence); min gap 0.2s
    _imu0 = np.loadtxt(f"{base}/imu.txt")
    _gt, _gy = _imu0[:, 0], np.linalg.norm(_imu0[:, 1:4], axis=1)
    _cum = np.concatenate([[0], np.cumsum(_gy[:-1] * np.diff(_gt))])
    _frame_rot = np.interp([st[0] for st in stamps], _gt, _cum)
    kf_idx = [0]
    for _i in range(1, len(stamps)):
        d_rot = np.degrees(_frame_rot[_i] - _frame_rot[kf_idx[-1]])
        d_t = stamps[_i][0] - stamps[kf_idx[-1]][0]
        if d_t >= 0.5 or (d_rot >= 12.0 and d_t >= 0.2):
            kf_idx.append(_i)
    print(f"kf2 keyframing: {len(kf_idx)} kf (fixed-rate would be {len(stamps)//5})", flush=True)
else:
    kf_idx = list(range(0, len(stamps), 5))
if a.max_kf > 0:
    kf_idx = kf_idx[: a.max_kf]

_noise = None
if a.factory_noise:
    _ic = json.load(open(f"{base}/aria_calibration.json"))["imu0"]
    _noise = (_ic["acc_noise_density"], _ic["gyro_noise_density"],
              _ic["acc_bias_random_walk_sigma"], _ic["gyro_bias_random_walk_sigma"])
    print(f"factory IMU noise: {_noise}", flush=True)
imu = IMUHandler(f"{base}/imu.txt", noise=_noise) if _noise else IMUHandler(f"{base}/imu.txt")
# gravity from the stillest 1s window in the first 5s (person moves from ~1s)
_best, _bw = None, 0.0
for _w in np.arange(0, 4.0, 0.25):
    _m = (imu.t - imu.t[0] >= _w) & (imu.t - imu.t[0] < _w + 1.0)
    _v = float(np.linalg.norm(imu.accel[_m].std(0)))
    if _best is None or _v < _best:
        _best, _bw = _v, _w
_m = (imu.t - imu.t[0] >= _bw) & (imu.t - imu.t[0] < _bw + 1.0)
acc0 = imu.accel[_m].mean(0)
print(f"gravity init: window t={_bw:.2f}s std={_best:.3f} |g|={np.linalg.norm(acc0):.3f}", flush=True)

# camera->body extrinsic (Aria cam0<->IMU rotation ~105 deg; conjugate ALL visual factors)
_c = yaml.safe_load(open(f"{base}/calib_cam0.yaml"))
Tic = np.array(_c["Tic"], dtype=np.float64)
if __import__("os").environ.get("EXT_FIX"):
    # device-constant ~2.9deg Tic rotation error found via precision-VIO (2026-07-16)
    from scipy.spatial.transform import Rotation as _Rot
    _Rd = _Rot.from_rotvec(-np.array([0.01074, -0.05062, 0.01700])).as_matrix()
    _T = np.eye(4); _T[:3, :3] = _Rd
    Tic = _T @ Tic
    print("EXT_FIX applied to Tic", flush=True)
Tci = np.linalg.inv(Tic)


def cam2body(Tc):
    """conjugate a camera-frame relative pose into the IMU/body frame"""
    if a.no_conjugation:
        return Tc   # round-1 ckpts learned body-frame outputs (training-loss frame bug)
    return Tic @ Tc @ Tci


rot_ang = np.degrees(np.arccos(np.clip((np.trace(Tic[:3, :3]) - 1) / 2, -1, 1)))
print(f"T_imu<-cam0 loaded; rot angle {rot_ang:.1f} deg", flush=True)

fe = MapAnythingFrontend(ckpt=a.ckpt or None)
mem = None
n_loops = 0
last_loop_kf = -(10**9)
if a.loop:
    from loopclosure import SpatialMemory

    mem = SpatialMemory()
    print("spatial memory loop closure: ON", flush=True)

anchor = None
n_anchors = 0
if a.anchor:
    from mapanchor import MapAnchor
    anchor = MapAnchor(a.anchor)
    print("LiDAR map anchoring: ON", flush=True)

pix = None
if a.pix:
    from pixfactors import PixRefiner
    cal = _c["calibration"]
    K3 = np.array([[cal[0], 0, cal[2]], [0, cal[1], cal[3]], [0, 0, 1.0]])
    pix = PixRefiner(K3, (_c["width"], _c["height"]))
    print("independent-pixel PnP factors: ON", flush=True)

geoclouds = {}   # kf -> thinned pointmap cloud in that kf's CAMERA frame (for --loopgeo/--scan2map)
n_geoloops = 0
last_geoloop = -(10**9)
if a.loopgeo:
    import open3d as o3d
    print("geometric loop closure: ON (position-gated pointmap ICP)", flush=True)
n_s2m = 0
if a.scan2map:
    import open3d as o3d
    print("scan-to-map: ON (window-to-fused-map ICP every 5 kf)", flush=True)

baro = None
if a.baro:
    _b = np.loadtxt(f"{base}/baro.txt")
    baro = (_b[:, 0], _b[:, 1])
    print(f"barometer z-factors: ON ({len(_b)} samples)", flush=True)

be = VIBackend(imu, acc0, vz_prior=not a.no_vz)
be.init(stamps[kf_idx[0]][0])

t0 = time.time()
world = {0: be.pose_of(0)}
prev_win = None  # (win_local list, poses) of previous window for consistency gating
n_downgraded = 0

for wi in range(1, len(kf_idx)):
    gi = kf_idx[wi]
    ts = stamps[gi][0]
    win_lo = max(0, wi - 7)
    win_local = list(range(win_lo, wi + 1))  # window of 8 keyframes
    paths = [stamps[kf_idx[k]][1] for k in win_local]
    if a.pix:
        poses, conf, scale, grids, gmasks = fe.infer_window_full(paths)
    elif a.dense or a.loopgeo or a.scan2map:
        poses, conf, scale, clouds = fe.infer_window_dense(paths)
    else:
        poses, conf, scale = fe.infer_window(paths)  # window-local metric poses (noisy scale)
    if NORMALIZE_SCALE:
        poses = poses.copy()
        poses[:, :3, 3] /= max(scale, 1e-6)  # up-to-scale mode
    newpos = len(win_local) - 1

    prev = wi - 1
    # window-to-window consistency gate: shared kfs must agree across windows
    win_ok = True
    if prev_win is not None:
        pw_local, pw_poses = prev_win
        shared = [k for k in win_local if k in pw_local]
        diffs = []
        for a_i in range(len(shared)):
            for b_i in range(a_i + 1, min(a_i + 3, len(shared))):
                ka, kb = shared[a_i], shared[b_i]
                Tc = rel_pose(poses[win_local.index(ka)], poses[win_local.index(kb)])
                Tp = rel_pose(pw_poses[pw_local.index(ka)], pw_poses[pw_local.index(kb)])
                diffs.append(np.linalg.norm(Tc[:3, 3] - Tp[:3, 3]))
        if diffs and float(np.median(diffs)) > 0.5:   # catastrophe net only — rebuild handler covers the rest
            win_ok = False
    prev_win = (win_local, poses)

    T_prev_new = cam2body(rel_pose(poses[newpos - 1], poses[newpos]))
    world[wi] = world[prev] @ T_prev_new

    if not win_ok:
        n_downgraded += 1
        bz = float(np.interp(ts, baro[0], baro[1])) if baro is not None else None
        be.add_kf(ts, [(prev, T_prev_new, True)], world[wi], baro_z=bz)
        if mem is not None:
            mem.add(wi, stamps[gi][1])
        continue

    rc = []
    for k in win_local[:-1][-3:]:
        Tk_new = cam2body(rel_pose(poses[win_local.index(k)], poses[newpos]))
        if not np.isfinite(Tk_new).all():
            continue
        tnorm = np.linalg.norm(Tk_new[:3, 3])
        span = wi - k
        if tnorm > 6.0 * 0.5 * span:  # implausible speed
            continue
        if a.kf2:
            # translation info scales with true baseline; proxy = |v_prev| * dt.
            # >=0.4m: normal 0.15; ->0: loosen to 0.5 (factor keeps only rotation info)
            _dtk = ts - stamps[kf_idx[k]][0]
            _pb = float(np.linalg.norm(be.vel_of(prev))) * _dtk
            _st = 0.15 if _pb >= 0.4 else float(np.interp(_pb, [0.0, 0.4], [0.5, 0.15]))
            rc.append((k, Tk_new, ("rt", 4.0, _st)))
        else:
            rc.append((k, Tk_new))
    # ---- independent-pixel PnP: replace regressed constraints with pixel-accurate
    # ones for adjacent AND one skip pair (longer baseline suppresses random walk) ----
    if a.pix and win_ok:
        n_pix = 0
        for kk, span in ((wi - 1, 1), (wi - 3, 3)):
            if kk < win_lo or kk < 0:
                continue
            li = win_local.index(kk)
            T_ref, psig, ninl = pix.refine(paths[li], paths[newpos], grids[li], gmasks[li])
            if T_ref is not None:
                Tb = cam2body(T_ref)
                rc = [c for c in rc if c[0] != kk]
                rc.append((kk, Tb, max(0.10, float(psig))))  # PnP translation inherits network depth error; only rotation is pixel-independent
                n_pix += 1
                if kk == prev:
                    world[wi] = world[prev] @ Tb
        if wi % 50 == 0 and n_pix:
            print(f"    [pix] kf{wi}: {n_pix} pixel factors", flush=True)

    # ---- dense refinement: replace the adjacent regressed pose with an ICP-refined
    # one measured against thousands of pointmap points (kills the regression floor) ----
    if a.dense and win_ok:
        import open3d as o3d
        T_init_cam = rel_pose(poses[newpos - 1], poses[newpos])   # cam_{prev} <- cam_{new}
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(clouds[newpos]))
        tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(clouds[newpos - 1]))
        src = src.voxel_down_sample(0.05)
        tgt = tgt.voxel_down_sample(0.05)
        tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.25, max_nn=20))
        rr = None
        Ticp = T_init_cam
        for thr in (0.5, 0.15):
            rr = o3d.pipelines.registration.registration_icp(
                src, tgt, thr, Ticp,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25))
            Ticp = rr.transformation
        dT = np.linalg.norm(np.array(Ticp)[:3, 3] - T_init_cam[:3, 3])
        if rr.fitness > 0.6 and dT < 0.5:
            sigma = float(max(0.02, rr.inlier_rmse))
            T_ref = cam2body(np.array(Ticp))
            rc = [c for c in rc if c[0] != prev]
            rc.append((prev, T_ref, sigma))
            world[wi] = world[prev] @ T_ref
    if not rc:  # never leave a kf unconstrained (yaw unobservable) -> one loose fallback
        rc = [(prev, T_prev_new, True)]
    bz = float(np.interp(ts, baro[0], baro[1])) if baro is not None else None
    be.add_kf(ts, rc, world[wi], baro_z=bz)

    if (a.loopgeo or a.scan2map) and win_ok:
        # store the FUSED window cloud in the newest kf's camera frame (all 8 views ->
        # near-360deg coverage, so rotation-phase revisits still overlap for ICP)
        _Tin = np.linalg.inv(poses[newpos])
        _fused = [(( _Tin[:3, :3] @ (poses[v][:3, :3] @ clouds[v].T + poses[v][:3, 3:4])).T + _Tin[:3, 3])[::8]
                  for v in range(len(win_local))]
        geoclouds[wi] = np.vstack(_fused).astype(np.float32)
        if len(geoclouds) > 800:
            geoclouds.pop(min(geoclouds))
        if a.loopgeo and wi - last_geoloop > 10:
            cur = be.pose_of(wi)
            cands = []
            for j in list(geoclouds.keys()):
                if wi - j < 30:
                    continue
                d = np.linalg.norm(be.pose_of(j)[:3, 3] - cur[:3, 3])
                if d < 12.0:   # gate MUST exceed expected drift (revisits appear 3-9m apart)
                    cands.append((d, j))
            cands.sort()
            for _, j in cands[:3]:
                # ICP: register cloud_i (src) onto cloud_j (tgt), init from backend rel pose (cam frames)
                X_i, X_j = be.pose_of(wi), be.pose_of(j)
                T_cj_ci = np.linalg.inv(X_j @ Tic) @ (X_i @ Tic)   # cam_j <- cam_i initial
                src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(geoclouds[wi].astype(np.float64)))
                tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(geoclouds[j].astype(np.float64)))
                src = src.voxel_down_sample(0.08); tgt = tgt.voxel_down_sample(0.08)
                tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.4, max_nn=20))
                T = T_cj_ci
                rr = None
                for thr in (6.0, 2.0, 0.6, 0.2):   # coarse start must cover drift-sized init error
                    rr = o3d.pipelines.registration.registration_icp(
                        src, tgt, thr, T,
                        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
                    T = rr.transformation
                if rr.fitness > 0.55 and rr.inlier_rmse < 0.25:
                    T_ji_body = cam2body(np.array(T))   # body_j <- body_i measurement
                    if be.add_loop(j, wi, T_ji_body):
                        n_geoloops += 1
                        last_geoloop = wi
                        print(f"    [GEOLOOP] kf{wi} <-> kf{j} fit={rr.fitness:.2f} rmse={rr.inlier_rmse:.2f} (total {n_geoloops})", flush=True)
                        break
                elif wi % 25 == 0:
                    print(f"    [geoloop-rej] kf{wi}<->kf{j} fit={rr.fitness:.2f} rmse={rr.inlier_rmse:.2f}", flush=True)


    if a.scan2map and win_ok and wi % 5 == 0 and wi > 20:
        # submap: past kfs within 15 m (skip the last 3 — they share this window's error)
        cur_t = be.pose_of(wi)[:3, 3]
        near = [j for j in geoclouds if wi - j > 3
                and np.linalg.norm(be.pose_of(j)[:3, 3] - cur_t) < 15.0]
        if len(near) >= 3:
            near = sorted(near)
            if len(near) > 40:   # span the FULL history, not just recent kfs
                near = [near[k] for k in np.linspace(0, len(near) - 1, 40).astype(int)]
            sub = []
            for j in near:
                Xc = be.pose_of(j) @ Tic          # cam_j -> world (current estimate)
                sub.append((Xc[:3, :3] @ geoclouds[j].T).T + Xc[:3, 3])
            sub = np.vstack(sub)
            X_i = be.pose_of(wi)
            T_wc_i = X_i @ Tic
            srcc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(
                ((T_wc_i[:3, :3] @ geoclouds[wi].T).T + T_wc_i[:3, 3])))
            tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sub))
            srcc = srcc.voxel_down_sample(0.08); tgt = tgt.voxel_down_sample(0.08)
            tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.4, max_nn=20))
            T = np.eye(4)
            rr = None
            for thr in (1.5, 0.5, 0.2):           # drift between corrections is small
                rr = o3d.pipelines.registration.registration_icp(
                    srcc, tgt, thr, T,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25))
                T = rr.transformation
            corr = np.linalg.norm(np.array(T)[:3, 3])
            if rr.fitness > 0.5 and rr.inlier_rmse < 0.25 and corr < 2.0:
                C = np.array(T)                    # world correction: p_fixed = C @ p_est
                jref = near[0]   # oldest overlapping kf: far-in-time tie = loop-closure-like
                X_j = be.pose_of(jref)
                T_ji = np.linalg.inv(X_j) @ (C @ X_i)   # body_j <- body_i corrected measurement
                if be.add_loop(jref, wi, T_ji):
                    n_s2m += 1
                    if n_s2m % 5 == 1:
                        print(f"    [S2M] kf{wi} vs {len(near)}kf submap fit={rr.fitness:.2f} "
                              f"rmse={rr.inlier_rmse:.2f} corr={corr:.2f}m (total {n_s2m})", flush=True)

    # ---- predictive spatial-memory loop closure ----
    if mem is not None:
        mem.add(wi, stamps[gi][1])
        if wi - last_loop_kf > 25:
            cur_t = be.pose_of(wi)[:3, 3]
            cand = {k: be.pose_of(k) for k in range(0, wi - 150, 3) if k >= 0}
            hit = mem.query(wi, cur_t, cand)
            if hit is not None:
                j, sim = hit
                nm, msc = mem.verify_pair(stamps[kf_idx[j]][1], stamps[gi][1])
                if nm < 120:
                    hit = None
            if hit is not None:
                vpair, _, _ = fe.infer_window([stamps[kf_idx[j]][1], stamps[gi][1]])
                T_ji = cam2body(rel_pose(vpair[0], vpair[1]))
                if np.isfinite(T_ji).all() and np.linalg.norm(T_ji[:3, 3]) < 8.0:
                    if be.add_loop(j, wi, T_ji):
                        n_loops += 1
                        last_loop_kf = wi
                        print(
                            f"    [LOOP] kf{wi} <-> kf{j} sim={sim:.3f} "
                            f"|t|={np.linalg.norm(T_ji[:3, 3]):.2f}m (total {n_loops})",
                            flush=True,
                        )

    # ---- LiDAR map anchoring: register window pointmap every 25 kf ----
    if anchor is not None and wi % 25 == 0 and wi > 30:
        _, _, wpts = fe.infer_window_with_points(paths)
        X_wb = be.pose_of(wi)                       # body pose (world)
        T_wc = X_wb @ Tic                           # camera pose (world)
        T_win_c = poses[newpos]                     # camera pose (window frame)
        Awm = T_wc @ np.linalg.inv(T_win_c)         # window -> world
        pts_w = (Awm[:3, :3] @ wpts.T).T + Awm[:3, 3]
        C, info = anchor.register(pts_w, X_wb[:3, 3])
        if C is not None:
            T_target = anchor.corrected_pose_world(C, X_wb)
            if be.add_anchor(wi, T_target):
                n_anchors += 1
                print(f"    [ANCHOR] kf{wi}: fit={info['fitness']:.2f} rmse={info['rmse']:.2f} "
                      f"|corr|={info['corr_t']:.2f}m/{info['corr_r']:.1f}deg (total {n_anchors})", flush=True)
        else:
            print(f"    [anchor-skip] kf{wi}: {info}", flush=True)

    if wi % 10 == 0:
        P = be.poses()
        ext = np.ptp(np.array([P[i][:3, 3] for i in P]), axis=0)
        print(
            f"  kf {wi}/{len(kf_idx)} t={time.time() - t0:.0f}s "
            f"extent={np.round(ext, 1)}m scale={scale:.2f}",
            flush=True,
        )

P = be.poses()
with open(a.out, "w") as f:
    for i in sorted(P):
        ts = stamps[kf_idx[i]][0]
        T = P[i]
        tr = T[:3, 3]
        q = Rotation.from_matrix(T[:3, :3]).as_quat()  # qx qy qz qw
        f.write(
            f"{int(round(ts * 1e9))} {tr[0]:.9f} {tr[1]:.9f} {tr[2]:.9f} "
            f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n"
        )
print(
    f"SLAM_DONE {len(P)} keyframes in {time.time() - t0:.0f}s "
    f"downgraded={n_downgraded} loops={n_loops if mem is not None else 0} geoloops={n_geoloops} s2m={n_s2m} anchors={n_anchors if anchor is not None else 0}",
    flush=True,
)
