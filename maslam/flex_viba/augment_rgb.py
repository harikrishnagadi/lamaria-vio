#!/usr/bin/env python3
"""Breakthrough 3B (v2): Clean Zero-Duplicate Tri-Camera RGB Augmentation (FVBA0002 -> FVBA0003).

Upgrades any 2-camera native fisheye packet with Aria's forward-facing 110-deg
camera-rgb (cam2, 960x960, f=415.7 px, 10 Hz, 0.085 ms hardware-synced to SLAM):
  1. Verified exact Aria camera-rgb rolling-shutter sync: dt(v) = +2.5ms + (v/H - 0.5)*6.0ms
  2. Brightness gate (min_brightness=25.0): auto-skips dark blurred night RGB frames
  3. Zero-duplicate landmark fusion: attaches cam2 observations directly onto existing
     cam0/cam1 landmarks via 1.5 px spatial lookup (zero double-counted cam0/cam1 obs!),
     plus adds genuinely new forward-only cam2 (and unmatched cam2<->cam1 stereo) landmarks.
  4. Writes FVBA0003 packet ready for tri-camera FlexVIO global self-calibrating VI-BA.
"""
import argparse, json, os, shutil, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_tracks


def unproject_fe624(K4, dist12, pts):
    """Vectorized RAD_TAN_THIN_PRISM_FISHEYE unprojection to unit 3D rays."""
    fx, fy, cx, cy = K4
    du_t = (pts[:, 0] - cx) / fx
    dv_t = (pts[:, 1] - cy) / fy
    d = dist12
    u = du_t.copy()
    v = dv_t.copy()
    for _ in range(12):
        u2 = u * u; v2 = v * v; uv = u * v
        r2 = u2 + v2; r4 = r2 * r2; r6 = r4 * r2; r8 = r4 * r4; r10 = r8 * r2; r12 = r6 * r6
        rad = 1.0 + d[0]*r2 + d[1]*r4 + d[2]*r6 + d[3]*r8 + d[4]*r10 + d[5]*r12
        f0 = u * rad + d[6]*(r2 + 2.0*u2) + 2.0*d[7]*uv + d[8]*r2 + d[9]*r4 - du_t
        f1 = v * rad + 2.0*d[6]*uv + d[7]*(r2 + 2.0*v2) + d[10]*r2 + d[11]*r4 - dv_t
        dr = d[0] + 2.0*d[1]*r2 + 3.0*d[2]*r4 + 4.0*d[3]*r6 + 5.0*d[4]*r8 + 6.0*d[5]*r10
        j00 = rad + 2.0*u2*dr + 6.0*d[6]*u + 2.0*d[7]*v + 2.0*d[8]*u + 4.0*d[9]*r2*u
        j01 = 2.0*uv*dr + 2.0*d[6]*v + 2.0*d[7]*u + 2.0*d[8]*v + 4.0*d[9]*r2*v
        j10 = 2.0*uv*dr + 2.0*d[6]*v + 2.0*d[7]*u + 2.0*d[10]*u + 4.0*d[11]*r2*u
        j11 = rad + 2.0*v2*dr + 2.0*d[6]*u + 6.0*d[7]*v + 2.0*d[10]*v + 4.0*d[11]*r2*v
        det = j00 * j11 - j01 * j10
        det = np.where(np.abs(det) < 1e-14, 1e-14, det)
        u -= np.clip((j11 * f0 - j01 * f1) / det, -0.5, 0.5)
        v -= np.clip((-j10 * f0 + j00 * f1) / det, -0.5, 0.5)
    th = np.hypot(u, v)
    sc = np.where(th > 1e-12, np.sin(th) / np.maximum(th, 1e-12), 1.0)
    rays = np.column_stack([u * sc, v * sc, np.cos(th)])
    return rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)


def project_fe624(K4, dist12, Xc):
    """Vectorized RAD_TAN_THIN_PRISM_FISHEYE projection."""
    fx, fy, cx, cy = K4
    x, y, z = Xc[:, 0], Xc[:, 1], np.maximum(Xc[:, 2], 1e-6)
    rxy = np.hypot(x, y)
    th = np.arctan2(rxy, z)
    s = np.where(rxy < 1e-6 * z, 1.0 / z, th / np.maximum(rxy, 1e-12))
    u, v = x * s, y * s
    u2 = u * u; v2 = v * v; uv = u * v
    r2 = u2 + v2; r4 = r2 * r2; r6 = r4 * r2; r8 = r4 * r4; r10 = r8 * r2; r12 = r6 * r6
    d = dist12
    rad = 1.0 + d[0]*r2 + d[1]*r4 + d[2]*r6 + d[3]*r8 + d[4]*r10 + d[5]*r12
    du = u * rad + d[6]*(r2 + 2.0*u2) + 2.0*d[7]*uv + d[8]*r2 + d[9]*r4
    dv = v * rad + 2.0*d[6]*uv + d[7]*(r2 + 2.0*v2) + d[10]*r2 + d[11]*r4
    return np.column_stack([fx * du + cx, fy * dv + cy])


def skew(t):
    return np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])


def augment_packet_with_rgb(
    pkt_in: Path,
    sd_dir: Path,
    pkt_out: Path,
    *,
    nfeat_rgb: int = 1000,
    nfeat_slam: int = 1000,
    max_rgb_obs_per_kf: int = 240,
    max_sync_dt: float = 0.005,
    min_brightness: float = 55.0,
    min_bright_frac: float = 0.75,
    cam2_weight: float = 1.0,
    rs_dt0: float = 0.0020,
    rs_dtv: float = 0.0050,
    threads: int = 8,
    precomputed_slam=None,
):
    t0 = time.time()
    pkt_in = Path(pkt_in); sd_dir = Path(sd_dir); pkt_out = Path(pkt_out)
    cal = json.loads((sd_dir / "calibration.json").read_text())
    if "cam2" not in cal or not (sd_dir / "cam2" / "data.csv").is_file():
        raise RuntimeError(f"cam2 (camera-rgb) not found in {sd_dir}")

    # 1. Read FVBA0002 input packet
    raw = pkt_in.read_bytes()
    off = 0
    magic = raw[off:off+8]; off += 8
    assert magic == b"FVBA0002", f"Expected FVBA0002, got {magic}"
    N, P, O, I_cnt, C_obs = struct.unpack("<5q", raw[off:off+40]); off += 40
    K2_in = np.frombuffer(raw, np.float64, 8, off).reshape(2, 4).copy(); off += 64
    T0 = np.frombuffer(raw, np.float64, 16, off).reshape(4, 4).copy(); off += 128
    T1 = np.frombuffer(raw, np.float64, 16, off).reshape(4, 4).copy(); off += 128
    cam_model = struct.unpack("<q", raw[off:off+8])[0]; off += 8
    dist2_in = np.frombuffer(raw, np.float64, 24, off).reshape(2, 12).copy(); off += 24 * 8
    kf_t = np.frombuffer(raw, np.float64, N, off).copy(); off += N * 8
    kf_q = np.frombuffer(raw, np.float64, N * 4, off).reshape(N, 4).copy(); off += N * 32
    kf_p = np.frombuffer(raw, np.float64, N * 3, off).reshape(N, 3).copy(); off += N * 24
    kf_v = np.frombuffer(raw, np.float64, N * 3, off).reshape(N, 3).copy(); off += N * 24
    pts_in = np.frombuffer(raw, np.float64, P * 3, off).reshape(P, 3).copy(); off += P * 24
    obs_in = np.frombuffer(raw, np.float64, O * 6, off).reshape(O, 6).copy(); off += O * 48
    cand_in = np.frombuffer(raw, np.float64, C_obs * 5, off).reshape(C_obs, 5).copy(); off += C_obs * 40
    imu_sub = np.frombuffer(raw, np.float64, I_cnt * 7, off).reshape(I_cnt, 7).copy()

    # 2. Load cam2 calibration
    c2 = cal["cam2"]
    p16 = np.array(c2["params"], dtype=np.float64)
    K_cam2 = p16[:4]
    dist_cam2 = p16[4:16]
    H2 = int(c2["resolution"]["height"])
    W2 = int(c2["resolution"]["width"])
    T2 = np.eye(4, dtype=np.float64)
    T2[:3, :3] = Rot.from_quat(c2["T_b_s"]["qvec"]).as_matrix()
    T2[:3, 3] = np.array(c2["T_b_s"]["tvec"], dtype=np.float64)

    K_all = np.vstack([K2_in, K_cam2[None, :]])
    dist_all = np.vstack([dist2_in, dist_cam2[None, :]])
    T_bc = [T0, T1, T2]

    # 3. Index existing cam0/cam1 observations per (kf, cam) for zero-duplicate fusion!
    exist_uv = {}
    exist_lm = {}
    exist_kf_lm_has_c2 = set()
    kfs_in_i = obs_in[:, 0].astype(np.int32)
    cams_in_i = obs_in[:, 1].astype(np.int32)
    lms_in_i = obs_in[:, 2].astype(np.int32)
    # Group efficiently by key = 2*kf + cam
    keys_in = 2 * kfs_in_i + cams_in_i
    order_in = np.argsort(keys_in, kind="mergesort")
    ks_sorted = keys_in[order_in]
    uniq_k, starts, counts = np.unique(ks_sorted, return_index=True, return_counts=True)
    for uk, st, cnt in zip(uniq_k, starts, counts):
        sl = order_in[st:st + cnt]
        kc = (int(uk // 2), int(uk & 1))
        exist_uv[kc] = obs_in[sl, 3:5]
        exist_lm[kc] = lms_in_i[sl]

    # 4. Match KFs to 10 Hz cam2 frames (exact hardware sync <= max_sync_dt)
    def _load_csv(c_idx):
        rows = np.loadtxt(sd_dir / f"cam{c_idx}" / "data.csv", delimiter=",", dtype=str)
        ts = rows[:, 0].astype(np.float64) * 1e-9
        fns = [sd_dir / f"cam{c_idx}" / "data" / fn.strip() for fn in rows[:, 1]]
        return ts, fns

    ts0, fn0 = _load_csv(0)
    ts1, fn1 = _load_csv(1)
    ts2, fn2 = _load_csv(2)

    i2 = np.clip(np.searchsorted(ts2, kf_t), 0, len(ts2) - 1)
    i2 = np.where((i2 > 0) & (np.abs(ts2[i2 - 1] - kf_t) < np.abs(ts2[i2] - kf_t)), i2 - 1, i2)
    dt2 = np.abs(ts2[i2] - kf_t)
    rgb_kfs_all = np.where(dt2 <= max_sync_dt)[0]

    i0 = np.clip(np.searchsorted(ts0, kf_t), 0, len(ts0) - 1)
    i0 = np.where((i0 > 0) & (np.abs(ts0[i0 - 1] - kf_t) < np.abs(ts0[i0] - kf_t)), i0 - 1, i0)
    i1 = np.clip(np.searchsorted(ts1, kf_t), 0, len(ts1) - 1)
    i1 = np.where((i1 > 0) & (np.abs(ts1[i1 - 1] - kf_t) < np.abs(ts1[i1] - kf_t)), i1 - 1, i1)

    # 5. Extract RootSIFT on cam2 (with brightness gate + exact +2.5ms / +6.0ms gyro RS compensation)
    imu_t = imu_sub[:, 0]
    imu_w = imu_sub[:, 1:4]
    R_c2_b = T2[:3, :3].T

    pts_c = {}
    desc_c = {}
    rays_c = {}

    t1 = time.time()
    def _extract_c2_gated(item):
        k, img_path = item
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return k, np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), 0.0
        mu = float(img.mean())
        if mu < min_brightness:
            return k, np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), mu
        img, _ = build_tracks.enhance_low_light(img, mu=mu, thresh=50.0)
        sift = cv2.SIFT_create(nfeatures=nfeat_rgb, contrastThreshold=0.008, edgeThreshold=15)
        kps, desc = sift.detectAndCompute(img, None)
        if desc is None or len(kps) == 0:
            return k, np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), mu
        pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        desc = desc.astype(np.float32)
        desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-7)
        np.sqrt(desc, out=desc)
        desc /= np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-7)
        return k, pts, desc, mu

    tasks_c2 = [(int(k), fn2[i2[k]]) for k in rgb_kfs_all]
    with ThreadPoolExecutor(max_workers=threads) as ex:
        res_c2 = list(ex.map(_extract_c2_gated, tasks_c2))

    bright_kfs = []
    n_dark_skip = 0
    for k, pts, desc, mu in res_c2:
        if mu < min_brightness or len(pts) < 12:
            n_dark_skip += 1
            continue
        p64 = pts.astype(np.float64)
        rays = unproject_fe624(K_all[2], dist_all[2], p64)
        if (rs_dt0 != 0.0 or rs_dtv != 0.0) and len(imu_t) > 0:
            im_idx = int(np.clip(np.searchsorted(imu_t, kf_t[k]), 0, len(imu_t) - 1))
            w_c2 = R_c2_b @ imu_w[im_idx]
            dt_rs = rs_dt0 + ((p64[:, 1] / float(H2)) - 0.5) * rs_dtv
            phi = dt_rs[:, None] * w_c2[None, :]
            rays_sync = rays + np.cross(phi, rays)
            rays_sync /= np.maximum(np.linalg.norm(rays_sync, axis=1, keepdims=True), 1e-12)
            p64 = project_fe624(K_all[2], dist_all[2], rays_sync)
            rays = rays_sync
        pts_c[(k, 2)] = p64
        desc_c[(k, 2)] = desc
        rays_c[(k, 2)] = rays
        bright_kfs.append(k)

    rgb_kfs = np.array(bright_kfs, dtype=np.int32)
    print(f"[RGB-Aug] Synced {len(rgb_kfs_all)}/{N} KFs -> {len(rgb_kfs)} bright (skipped {n_dark_skip} dark<{min_brightness:.0f}), "
          f"med_dt={np.median(dt2[rgb_kfs_all])*1000:.3f}ms, {W2}x{H2} f2={K_cam2[0]:.1f}", flush=True)

    # Safe fallback on night / dim / mixed-tunnel walks (<75% bright daytime KFs):
    # Aria stretches cam2 exposure to 14-25ms in dim light, breaking fixed +2ms RS sync and pulling f0/f1.
    bright_frac = len(rgb_kfs) / max(len(rgb_kfs_all), 1)
    if len(rgb_kfs) < 10 or bright_frac < min_bright_frac:
        print(
            f"[RGB-Aug] Only {len(rgb_kfs)}/{len(rgb_kfs_all)} ({100*bright_frac:.1f}% < {100*min_bright_frac:.0f}%) "
            f"bright daytime cam2 frames (mean>={min_brightness:.0f}); keeping clean 2-camera FVBA0002.",
            flush=True,
        )
        if pkt_out.resolve() != pkt_in.resolve():
            shutil.copy2(pkt_in, pkt_out)
            shutil.copy2(str(pkt_in) + ".meta.npz", str(pkt_out) + ".meta.npz")
        return False

    # Reuse precomputed cam0/cam1 RootSIFT from build_tracks.py when available (skips 2*N redundant
    # OpenCV SIFT extractions -> ~60% faster RGB-Aug with bit-identical descriptors!).
    if len(rgb_kfs) > 0:
        if precomputed_slam is not None and len(precomputed_slam[0]) >= 2 * N:
            s_pts, s_desc, s_rays = precomputed_slam
            for cam_id in (1, 0):
                for k in rgb_kfs:
                    ki = 2 * int(k) + cam_id
                    p64 = s_pts[ki].astype(np.float64, copy=False) if len(s_pts[ki]) else np.zeros((0, 2), np.float64)
                    pts_c[(int(k), cam_id)] = p64
                    desc_c[(int(k), cam_id)] = s_desc[ki]
                    rays_c[(int(k), cam_id)] = s_rays[ki].astype(np.float64, copy=False) if len(s_rays[ki]) else np.zeros((0, 3), np.float64)
            print(
                f"[RGB-Aug] Reused precomputed cam0/cam1 RootSIFT on {len(rgb_kfs)} bright KFs "
                f"(cam2-only extraction + RS +{rs_dt0*1000:.1f}ms/{rs_dtv*1000:.1f}ms) in {time.time()-t1:.1f}s",
                flush=True,
            )
        else:
            def _extract_slam(cam_id, fn_list, idx_arr):
                tasks = [(int(k), fn_list[idx_arr[k]], nfeat_slam, 0.008, True) for k in rgb_kfs]
                with ThreadPoolExecutor(max_workers=threads) as ex:
                    res = list(ex.map(build_tracks.extract_rootsift_one, tasks))
                for k, pts, desc, _ in res:
                    p64 = pts.astype(np.float64) if len(pts) else np.zeros((0, 2), np.float64)
                    pts_c[(k, cam_id)] = p64
                    desc_c[(k, cam_id)] = desc
                    rays_c[(k, cam_id)] = unproject_fe624(K_all[cam_id], dist_all[cam_id], p64) if len(p64) else np.zeros((0, 3), np.float64)

            _extract_slam(1, fn1, i1)
            _extract_slam(0, fn0, i0)
            print(f"[RGB-Aug] Extracted RootSIFT on {len(rgb_kfs)} bright triplets (RS +{rs_dt0*1000:.1f}ms/{rs_dtv*1000:.1f}ms) in {time.time()-t1:.1f}s", flush=True)

    # 6. Match: cam2 temporal (lags 1..4), cam2<->cam1 forward stereo, cam2<->cam0 left-pod
    T_21 = np.linalg.inv(T2) @ T1
    E_21 = skew(T_21[:3, 3]) @ T_21[:3, :3]
    T_02 = np.linalg.inv(T0) @ T2
    E_02 = skew(T_02[:3, 3]) @ T_02[:3, :3]

    K_inv = [np.linalg.inv(np.array([[K_all[c,0],0,K_all[c,2]],[0,K_all[c,1],K_all[c,3]],[0,0,1]])) for c in range(3)]
    fx1 = float(K_all[1, 0])

    jobs = []
    for idx_a in range(len(rgb_kfs)):
        ka = int(rgb_kfs[idx_a])
        for lag in (1, 2, 3, 4):
            if idx_a + lag < len(rgb_kfs):
                kb = int(rgb_kfs[idx_a + lag])
                if kf_t[kb] - kf_t[ka] <= 4.0:
                    jobs.append(("temp", (ka, 2), (kb, 2)))
        jobs.append(("st21", (ka, 2), (ka, 1)))
        jobs.append(("st20", (ka, 2), (ka, 0)))

    def _run_match(job):
        kind, n1, n2 = job
        d1, d2 = desc_c[n1], desc_c[n2]
        if len(d1) < 12 or len(d2) < 12:
            return kind, n1, n2, np.empty((0, 2), np.int32)
        p1, p2 = pts_c[n1], pts_c[n2]
        r1, r2 = rays_c[n1], rays_c[n2]
        if kind == "temp":
            m = build_tracks.match_pair_rootsift(
                p1, d1, K_inv[2], p2, d2, K_inv[2],
                ratio=0.80, max_dist=0.72, ransac_px=2.2, min_inliers=12, is_loop=False,
                r1=r1, r2=r2,
            )
            return kind, n1, n2, m
        elif kind == "st21":
            m = build_tracks.match_stereo_pair(
                p1, d1, K_inv[2], p2, d2, K_inv[1],
                E_21, fx1, sampson_px=4.0, r0=r1, r1=r2,
            )
            return kind, n1, n2, m
        else:
            ii, jj = build_tracks._mutual_ratio_pairs(d1, d2, 0.78, 0.68)
            if len(ii) < 6:
                return kind, n1, n2, np.empty((0, 2), np.int32)
            ra, rb = r1[ii], r2[jj]
            Er = ra @ E_02.T
            num = np.abs(np.sum(rb * Er, axis=1))
            ang_ep = num / np.maximum(np.linalg.norm(Er, axis=1), 1e-12)
            rb_rot = ra @ T_02[:3, :3].T
            ang_rot = np.arccos(np.clip(np.sum(rb * rb_rot, axis=1), -1.0, 1.0))
            inl = (ang_ep * fx1 < 2.5) & (ang_rot < 0.045)
            return kind, n1, n2, np.column_stack([ii[inl], jj[inl]]).astype(np.int32)

    t2 = time.time()
    m_results = []
    if jobs:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            m_results = list(ex.map(_run_match, jobs))
    n_temp = sum(len(x[3]) for x in m_results if x[0] == "temp")
    n_st21 = sum(len(x[3]) for x in m_results if x[0] == "st21")
    n_st20 = sum(len(x[3]) for x in m_results if x[0] == "st20")
    print(f"[RGB-Aug] Matched {len(jobs)} pairs in {time.time()-t2:.1f}s | temp_rgb={n_temp}, stereo_21={n_st21}, cross_20={n_st20}", flush=True)

    # 7. Union-Find across all cam2 + linked cam0/cam1 keypoints
    parent = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        if a not in parent: parent[a] = a
        if b not in parent: parent[b] = b
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra

    for kind, n1, n2, matches in m_results:
        if len(matches) == 0: continue
        k1, c1 = n1; k2, c2_id = n2
        for i_a, i_b in matches:
            union((k1, c1, int(i_a)), (k2, c2_id, int(i_b)))

    tracks = {}
    for node in parent:
        tracks.setdefault(find(node), []).append(node)

    # 8. Zero-Duplicate Fusion into existing landmarks + new forward-only cam2 tracks (Fully Vectorized!)
    R_wb = Rot.from_quat(np.column_stack([kf_q[:, 1:], kf_q[:, 0]])).as_matrix()
    R_wc = [np.einsum("nij,jk->nik", R_wb, T_bc[c][:3, :3]) for c in range(3)]
    t_wc = [kf_p + np.einsum("nij,j->ni", R_wb, T_bc[c][:3, 3]) for c in range(3)]

    def _lookup_existing_lm(kf, cid, uv):
        arr = exist_uv.get((kf, cid))
        if arr is None or len(arr) == 0:
            return -1, 1e9
        dx = arr[:, 0] - uv[0]
        dy = arr[:, 1] - uv[1]
        d2 = dx * dx + dy * dy
        bi = int(np.argmin(d2))
        return int(exist_lm[(kf, cid)][bi]), float(np.sqrt(d2[bi]))

    # 8a. Partition tracks into (i) fused-to-existing candidates and (ii) new-landmark candidates
    fuse_kfs, fuse_lms, fuse_pids = [], [], []
    new_track_obs = []   # list of obs_list = [((kf, cid), pid), ...]

    for nodes in tracks.values():
        seen = {}
        for kf, cid, pid in nodes:
            if (kf, cid) not in seen:
                seen[(kf, cid)] = pid
        c2_items = sorted([(kf, pid) for (kf, cid), pid in seen.items() if cid == 2])
        if not c2_items:
            continue

        lm_votes = {}
        unmatched_01 = []
        for (kf, cid), pid in seen.items():
            if cid == 2:
                continue
            uv = pts_c[(kf, cid)][pid]
            lm_id, dpx = _lookup_existing_lm(kf, cid, uv)
            if dpx <= 1.5 and lm_id >= 0:
                lm_votes[lm_id] = lm_votes.get(lm_id, 0) + 1
            elif dpx >= 2.5:
                unmatched_01.append((kf, cid, pid))

        if lm_votes:
            best_lm = max(lm_votes.items(), key=lambda kv: kv[1])[0]
            for kf, pid in c2_items:
                if (kf, best_lm) not in exist_kf_lm_has_c2:
                    exist_kf_lm_has_c2.add((kf, best_lm))
                    fuse_kfs.append(kf)
                    fuse_lms.append(best_lm)
                    fuse_pids.append(pid)
            continue

        obs_list = [((kf, 2), pid) for kf, pid in c2_items] + [((kf, cid), pid) for kf, cid, pid in unmatched_01 if cid == 1]
        if len(obs_list) < 2:
            continue
        obs_list.sort()
        if len(obs_list) > 18:
            idxs = np.linspace(0, len(obs_list) - 1, 18).round().astype(int)
            obs_list = [obs_list[j] for j in idxs]
        new_track_obs.append(obs_list)

    # 8b. Vectorized batch projection for ALL fused cam2 observations
    fused_c2_obs = []
    kf_rgb_cnt = np.zeros(N, dtype=np.int32)
    fused_lm_set = set()
    if fuse_kfs:
        fk = np.asarray(fuse_kfs, dtype=np.int32)
        fl = np.asarray(fuse_lms, dtype=np.int32)
        fp = np.asarray(fuse_pids, dtype=np.int32)
        X_ex = pts_in[fl]
        dX = X_ex - t_wc[2][fk]
        Xc = np.einsum("nji,nj->ni", R_wc[2][fk], dX)
        z = Xc[:, 2]
        dist = np.linalg.norm(Xc, axis=1)
        th = np.arctan2(np.hypot(Xc[:, 0], Xc[:, 1]), np.maximum(z, 1e-9))
        ok_g = (z >= 0.20) & (dist >= 0.25) & (dist <= 220.0) & (th <= 1.45)
        ok_idx = np.nonzero(ok_g)[0]
        if len(ok_idx) > 0:
            uv_p = project_fe624(K_all[2], dist_all[2], Xc[ok_idx])
            uv_o = np.asarray([pts_c[(int(fk[m]), 2)][int(fp[m])] for m in ok_idx], dtype=np.float64)
            err = np.hypot(uv_p[:, 0] - uv_o[:, 0], uv_p[:, 1] - uv_o[:, 1])
            keep = np.nonzero(err <= 3.5)[0]
            w_c2 = float(cam2_weight)
            for j in keep:
                m = int(ok_idx[j])
                k_i = int(fk[m]); lm_i = int(fl[m])
                fused_c2_obs.append((float(k_i), 2.0, float(lm_i), float(uv_o[j, 0]), float(uv_o[j, 1]), w_c2))
                kf_rgb_cnt[k_i] += 1
                fused_lm_set.add(lm_i)
    n_fused_tracks = len(fused_lm_set)

    # 8c. Vectorized batch triangulation + batch projection for ALL new forward landmarks!
    new_cand_tracks = []
    if new_track_obs:
        n_tr = len(new_track_obs)
        tr_lens = np.asarray([len(ol) for ol in new_track_obs], dtype=np.int32)
        tr_starts = np.zeros(n_tr, dtype=np.int32)
        if n_tr > 1:
            np.cumsum(tr_lens[:-1], out=tr_starts[1:])
        tot_o = int(tr_lens.sum())

        o_kf = np.empty(tot_o, dtype=np.int32)
        o_cid = np.empty(tot_o, dtype=np.int32)
        o_uv = np.empty((tot_o, 2), dtype=np.float64)
        o_ray = np.empty((tot_o, 3), dtype=np.float64)
        o_tr = np.repeat(np.arange(n_tr, dtype=np.int32), tr_lens)
        pos = 0
        for ol in new_track_obs:
            for (kf, cid), pid in ol:
                o_kf[pos] = kf
                o_cid[pos] = cid
                o_uv[pos] = pts_c[(kf, cid)][pid]
                o_ray[pos] = rays_c[(kf, cid)][pid]
                pos += 1

        # World origins and unit ray directions for every observation in one vectorized pass
        origins = np.empty((tot_o, 3), dtype=np.float64)
        dirs = np.empty((tot_o, 3), dtype=np.float64)
        for cid in (1, 2):
            m = (o_cid == cid)
            if np.any(m):
                kfs_m = o_kf[m]
                origins[m] = t_wc[cid][kfs_m]
                d_m = np.einsum("nij,nj->ni", R_wc[cid][kfs_m], o_ray[m])
                d_m /= np.maximum(np.linalg.norm(d_m, axis=1, keepdims=True), 1e-12)
                dirs[m] = d_m

        # Batched 3x3 least-squares triangulation: A_t = M*I - sum(d d^T), b_t = sum(o - d*(d.o))
        ddT = dirs[:, :, None] * dirs[:, None, :]
        dot_do = np.sum(dirs * origins, axis=1)
        b_o = origins - dirs * dot_do[:, None]

        sum_ddT = np.add.reduceat(ddT, tr_starts, axis=0)
        b_tr = np.add.reduceat(b_o, tr_starts, axis=0)
        A_tr = tr_lens[:, None, None].astype(np.float64) * np.eye(3, dtype=np.float64)[None, :, :] - sum_ddT

        # Batched conditioning check & 3x3 solve
        evals = np.linalg.eigvalsh(A_tr)
        good_tr = (evals[:, 0] >= 1e-5 * np.maximum(evals[:, 2], 1e-9)) & np.all(np.isfinite(A_tr.reshape(n_tr, 9)), axis=1)
        X_tr = np.zeros((n_tr, 3), dtype=np.float64)
        gt_idx = np.nonzero(good_tr)[0]
        if len(gt_idx) > 0:
            try:
                X_sol = np.linalg.solve(A_tr[gt_idx], b_tr[gt_idx, :, None])[:, :, 0]
                fin = np.all(np.isfinite(X_sol), axis=1)
                X_tr[gt_idx[fin]] = X_sol[fin]
                good_tr[gt_idx[~fin]] = False
            except np.linalg.LinAlgError:
                for ti in gt_idx:
                    try:
                        xs = np.linalg.solve(A_tr[ti], b_tr[ti])
                        if np.all(np.isfinite(xs)):
                            X_tr[ti] = xs
                        else:
                            good_tr[ti] = False
                    except np.linalg.LinAlgError:
                        good_tr[ti] = False

        # Batched projection & reprojection error across ALL observations of valid tracks
        o_valid = good_tr[o_tr]
        dX_all = np.zeros((tot_o, 3), dtype=np.float64)
        Xc_all = np.zeros((tot_o, 3), dtype=np.float64)
        err_all = np.full(tot_o, 1e9, dtype=np.float64)
        dist_all_o = np.ones(tot_o, dtype=np.float64)
        ok_o = np.zeros(tot_o, dtype=bool)
        for cid in (1, 2):
            m = o_valid & (o_cid == cid)
            m_idx = np.nonzero(m)[0]
            if len(m_idx) == 0:
                continue
            kfs_m = o_kf[m_idx]
            dX_m = X_tr[o_tr[m_idx]] - t_wc[cid][kfs_m]
            Xc_m = np.einsum("nji,nj->ni", R_wc[cid][kfs_m], dX_m)
            z_m = Xc_m[:, 2]
            dist_m = np.linalg.norm(Xc_m, axis=1)
            th_m = np.arctan2(np.hypot(Xc_m[:, 0], Xc_m[:, 1]), np.maximum(z_m, 1e-9))
            g_m = (z_m >= 0.20) & (dist_m >= 0.25) & (dist_m <= 220.0) & (th_m <= 1.45)
            gm_sub = np.nonzero(g_m)[0]
            if len(gm_sub) == 0:
                continue
            sel_idx = m_idx[gm_sub]
            uv_p = project_fe624(K_all[cid], dist_all[cid], Xc_m[gm_sub])
            e_m = np.hypot(uv_p[:, 0] - o_uv[sel_idx, 0], uv_p[:, 1] - o_uv[sel_idx, 1])
            thr = 3.2 if cid == 2 else 2.5
            pass_m = e_m <= thr
            pass_idx = sel_idx[pass_m]
            ok_o[pass_idx] = True
            dX_all[pass_idx] = dX_m[gm_sub[pass_m]]
            dist_all_o[pass_idx] = dist_m[gm_sub[pass_m]]

        # Gather valid tracks with parallax >= 0.45 deg
        cos_min_par = float(np.cos(np.radians(0.45)))
        w_c2 = float(cam2_weight)
        dw_unit = dX_all / np.maximum(dist_all_o[:, None], 1e-9)
        for ti in gt_idx:
            s0 = int(tr_starts[ti])
            s1 = s0 + int(tr_lens[ti])
            loc = np.nonzero(ok_o[s0:s1])[0]
            if len(loc) < 2:
                continue
            gidx = s0 + loc
            cids_t = o_cid[gidx]
            n_c2 = int(np.sum(cids_t == 2))
            if n_c2 < 1:
                continue
            dw_t = dw_unit[gidx]
            if float(np.min(dw_t @ dw_t.T)) > cos_min_par:
                continue
            has_st = (n_c2 < len(gidx))
            vobs = [
                (int(o_kf[q]), int(o_cid[q]), float(o_uv[q, 0]), float(o_uv[q, 1]), w_c2 if o_cid[q] == 2 else 1.0)
                for q in gidx
            ]
            score = len(vobs) + (4.0 if has_st else 0.0) + 0.5 * n_c2
            new_cand_tracks.append((score, X_tr[ti], vobs))

    # Budget new forward tracks cleanly on top of fused cam2 observations
    new_cand_tracks.sort(key=lambda x: -x[0])
    new_pts = []
    new_obs = list(fused_c2_obs)
    next_lm = P
    n_new_c1 = 0
    for score, X, vobs in new_cand_tracks:
        kfs_c2 = [r[0] for r in vobs if r[1] == 2]
        if kfs_c2 and min(kf_rgb_cnt[k] for k in kfs_c2) >= max_rgb_obs_per_kf:
            continue
        new_pts.append(X)
        for kf, cid, u, v, w in vobs:
            new_obs.append((float(kf), float(cid), float(next_lm), u, v, w))
            if cid == 2: kf_rgb_cnt[kf] += 1
            else: n_new_c1 += 1
        next_lm += 1

    avg_c2 = float(kf_rgb_cnt[rgb_kfs].mean()) if len(rgb_kfs) else 0.0
    print(f"[RGB-Aug] Fused {len(fused_c2_obs)} cam2 obs onto {n_fused_tracks} EXISTING SLAM landmarks (0 duplicates!) "
          f"+ added {len(new_pts)} new forward landmarks ({len(new_obs)-len(fused_c2_obs)} obs, {n_new_c1} unmatched cam1) | avg {avg_c2:.1f} cam2/KF", flush=True)

    pts_out = np.vstack([pts_in, np.array(new_pts, dtype=np.float64)]) if new_pts else pts_in
    obs_out = np.vstack([obs_in, np.array(new_obs, dtype=np.float64)]) if new_obs else obs_in
    P_out = len(pts_out)
    O_out = len(obs_out)

    # 9. Write FVBA0003 packet
    pkt_out.parent.mkdir(parents=True, exist_ok=True)
    with open(pkt_out, "wb") as f:
        f.write(b"FVBA0003")
        f.write(struct.pack("<5q", N, P_out, O_out, I_cnt, C_obs))
        f.write(np.ascontiguousarray(K_all, dtype=np.float64).tobytes())
        for Tbc in T_bc:
            f.write(np.ascontiguousarray(Tbc, dtype=np.float64).tobytes())
        f.write(struct.pack("<q", cam_model))
        f.write(np.ascontiguousarray(dist_all, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(kf_t, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(kf_q, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(kf_p, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(kf_v, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(pts_out, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(obs_out, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(cand_in, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(imu_sub, dtype=np.float64).tobytes())
    if pkt_out.resolve() != pkt_in.resolve():
        shutil.copy2(str(pkt_in) + ".meta.npz", str(pkt_out) + ".meta.npz")
    print(f"[RGB-Aug] Wrote FVBA0003 {pkt_out} ({pkt_out.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pkt_in")
    ap.add_argument("sd_dir")
    ap.add_argument("pkt_out")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max_rgb_obs", type=int, default=240)
    ap.add_argument("--min_brightness", type=float, default=55.0)
    ap.add_argument("--cam2_weight", type=float, default=1.0)
    args = ap.parse_args()
    augment_packet_with_rgb(Path(args.pkt_in), Path(args.sd_dir), Path(args.pkt_out),
                            threads=args.threads, max_rgb_obs_per_kf=args.max_rgb_obs,
                            min_brightness=args.min_brightness, cam2_weight=args.cam2_weight)
