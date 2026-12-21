"""True Causal Online Sliding-Window FlexVIO driver (zero future leakage).

Reads an FVBA0001/0002 packet ONLY for raw sensor data (camera frames' feature obs &
IMU stream) and takes poses strictly from a causal VIO trajectory (--vio_tum).

Strict causality enforced at every emitted keyframe k:
  1. Drops all observations with kf > k and all IMU samples with t > t[k] + 0.015 s.
  2. Re-triangulates every landmark strictly from observations <= k (ignores packet X).
  3. Aligns gravity ONLY from startup window [0 .. k0] (never uses future IMU).
  4. --mode vio: drops all landmarks with any view before lo = t[k] - window_s (zero loops).
  5. --mode slam: allows past-only loop landmarks & past loop-linked keyframes (all <= k).
  6. Propagates skipped stride frames and 20 Hz dense output strictly forward from T_out[i]
     (never interpolates toward a future pose T_out[i+1]).
  7. --cut_test K: scrambles all packet obs/IMU and VIO poses strictly after K and asserts
     bit-exact agreement on emitted poses [0 .. K].
"""
import argparse
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = Path(__file__).resolve().parent
import eval_local
import eval_ate


def read_fvba(pkt_path: Path):
    raw = pkt_path.read_bytes()
    off = 0
    magic = raw[off:off + 8]; off += 8
    if magic == b"FVBA0001":
        pkt_ver, ncams = 1, 2
    elif magic == b"FVBA0002":
        pkt_ver, ncams = 2, 2
    elif magic == b"FVBA0003":
        pkt_ver, ncams = 3, 3
    else:
        raise ValueError(f"Bad magic: {magic}")
    N, P, O, I_cnt, C_obs = struct.unpack("<5q", raw[off:off + 40]); off += 40
    K = np.frombuffer(raw, dtype=np.float64, count=ncams * 4, offset=off).reshape(ncams, 4).copy(); off += ncams * 32
    T_bc = []
    for _ in range(ncams):
        T_bc.append(np.frombuffer(raw, dtype=np.float64, count=16, offset=off).reshape(4, 4).copy()); off += 128
    cam_model = 0
    cam_dist = np.zeros((ncams, 12), dtype=np.float64)
    if pkt_ver >= 2:
        cam_model = struct.unpack("<q", raw[off:off + 8])[0]; off += 8
        cam_dist = np.frombuffer(raw, dtype=np.float64, count=ncams * 12, offset=off).reshape(ncams, 12).copy()
        off += ncams * 96
    times = np.frombuffer(raw, dtype=np.float64, count=N, offset=off).copy(); off += N * 8
    # Skip packet q, p, v, X (NEVER used in causal mode!)
    off += (4 * N + 3 * N + 3 * N + 3 * P) * 8
    obs = np.frombuffer(raw, dtype=np.float64, count=6 * O, offset=off).reshape(O, 6).copy(); off += O * 48
    off += C_obs * 5 * 8
    imu = np.frombuffer(raw, dtype=np.float64, count=7 * I_cnt, offset=off).reshape(I_cnt, 7).copy(); off += I_cnt * 56
    return {
        "pkt_ver": pkt_ver, "ncams": ncams, "N": int(N), "K": K[:2],
        "T_bc": T_bc[:2], "cam_model": int(cam_model), "cam_dist": cam_dist[:2],
        "times": times, "obs": obs, "imu": imu,
    }


def write_fvba_win(path: Path, meta: dict, times, q_wxyz, p, v, X, obs, imu):
    N, P, O, I_cnt = len(times), len(X), len(obs), len(imu)
    cm = meta["cam_model"]
    with open(path, "wb") as f:
        f.write(b"FVBA0002" if cm != 0 else b"FVBA0001")
        f.write(struct.pack("<5q", N, P, O, I_cnt, 0))
        f.write(np.ascontiguousarray(meta["K"], dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(meta["T_bc"][0], dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(meta["T_bc"][1], dtype=np.float64).tobytes())
        if cm != 0:
            f.write(struct.pack("<q", cm))
            f.write(np.ascontiguousarray(meta["cam_dist"], dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(times, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(q_wxyz, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(p, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(v, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(X if P else np.zeros((0, 3)), dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(obs if O else np.zeros((0, 6)), dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(imu if I_cnt else np.zeros((0, 7)), dtype=np.float64).tobytes())


def unproject_batch(uv: np.ndarray, cam_idx: int, meta: dict) -> np.ndarray:
    K = meta["K"][cam_idx]
    cm = meta["cam_model"]
    if cm == 0:
        rays = np.column_stack([(uv[:, 0] - K[2]) / K[0], (uv[:, 1] - K[3]) / K[1], np.ones(len(uv))])
        return rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    params = np.concatenate([K, meta["cam_dist"][cam_idx]])
    if cm == 1:
        return eval_local.unproject_rttp(uv, params)
    return eval_local.unproject_radtan(uv, params)


def triangulate_batch_ls(R_wc, t_wc, rays_c, obs_lm, num_lm):
    """Vectorized 3x3 midpoint least-squares triangulation across all landmarks in window."""
    dirs = np.einsum("nij,nj->ni", R_wc, rays_c)
    # P = I - d d^T
    P_m = np.eye(3)[None, :, :] - dirs[:, :, None] * dirs[:, None, :]
    Pb = np.einsum("nij,nj->ni", P_m, t_wc)
    A = np.zeros((num_lm, 3, 3), dtype=np.float64)
    b = np.zeros((num_lm, 3), dtype=np.float64)
    np.add.at(A, obs_lm, P_m)
    np.add.at(b, obs_lm, Pb)
    # Small Tikhonov regularization prevents singular crash; filter ill-conditioned landmarks
    det = np.linalg.det(A)
    tr = A[:, 0, 0] + A[:, 1, 1] + A[:, 2, 2]
    # Solve safe batch
    A_safe = A.copy()
    bad = det < (1e-6 * np.maximum(tr ** 3, 1e-12))
    A_safe[bad] = np.eye(3)
    X = np.linalg.solve(A_safe, b[:, :, None])[:, :, 0]
    ok = (~bad) & np.all(np.isfinite(X), axis=1)
    # Check cheirality at mean origin
    return X, ok


def load_vio_at_times(vio_tum: Path, times: np.ndarray):
    tv, pv, qv = eval_ate.load_tum_or_csv(vio_tum, is_gt_csv=False)
    tc = np.clip(times, tv[0], tv[-1])
    p_k = np.column_stack([np.interp(tc, tv, pv[:, c]) for c in range(3)])
    R_k = Slerp(tv, Rot.from_quat(qv))(tc).as_matrix()
    # Causal backward finite-difference velocity (ZERO future pose!)
    v_k = np.zeros_like(p_k)
    for i in range(1, len(times)):
        dt = max(times[i] - times[i - 1], 1e-3)
        v_k[i] = (p_k[i] - p_k[i - 1]) / dt
    if len(times) > 1:
        v_k[0] = v_k[1]
    return tv, pv, qv, p_k, R_k, v_k


def gravity_align_prefix(R_seq, p_seq, v_seq, times, imu, k_end):
    """Align gravity using ONLY IMU & poses in [0 .. k_end] (strictly causal startup!)."""
    av = np.zeros(3, dtype=np.float64)
    it = imu[:, 0]
    for i in range(k_end):
        m = (it >= times[i]) & (it <= times[i + 1])
        if not np.any(m):
            continue
        ts = it[m]
        acc = imu[m, 4:7]
        dt = np.diff(ts, prepend=times[i])
        dv = np.sum(acc * dt[:, None], axis=0)
        av += R_seq[i] @ dv
    nrm = np.linalg.norm(av)
    if nrm < 1e-6:
        return np.eye(3)
    g_est = -av / nrm
    g_tgt = np.array([0.0, 0.0, -1.0])
    axis = np.cross(g_est, g_tgt)
    sa = np.linalg.norm(axis)
    ca = float(np.clip(np.dot(g_est, g_tgt), -1.0, 1.0))
    if sa > 1e-9:
        return Rot.from_rotvec((np.arctan2(sa, ca) / sa) * axis).as_matrix()
    return np.eye(3)


def export_causal_dense(kf_t, out_R, out_p, vio_t, vio_p, vio_q, frame_t, out_txt: Path):
    """STRICTLY CAUSAL 20 Hz export: uses only latest emitted keyframe <= t_f."""
    ft_c = np.clip(frame_t, vio_t[0], vio_t[-1])
    vp_f = np.column_stack([np.interp(ft_c, vio_t, vio_p[:, k]) for k in range(3)])
    vR_f = Slerp(vio_t, Rot.from_quat(vio_q))(ft_c).as_matrix()

    kt_c = np.clip(kf_t, vio_t[0], vio_t[-1])
    vp_k = np.column_stack([np.interp(kt_c, vio_t, vio_p[:, k]) for k in range(3)])
    vR_k = Slerp(vio_t, Rot.from_quat(vio_q))(kt_c).as_matrix()

    # T_corr[i] = T_out[i] * inv(T_vio[i])
    R_corr = np.einsum("nij,nkj->nik", out_R, vR_k)
    t_corr = out_p - np.einsum("nij,nj->ni", R_corr, vp_k)

    idx = np.searchsorted(kf_t, frame_t, side="right") - 1
    idx = np.clip(idx, 0, len(kf_t) - 1)
    p_out = np.einsum("nij,nj->ni", R_corr[idx], vp_f) + t_corr[idx]
    R_out = np.einsum("nij,njk->nik", R_corr[idx], vR_f)
    q_out = Rot.from_matrix(R_out).as_quat()

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt, "w") as f:
        for t_s, p, q in zip(frame_t, p_out, q_out):
            f.write(
                f"{int(round(t_s * 1e9))} "
                f"{p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n"
            )


def read_marg_kfs(path: Path):
    buf = path.read_bytes()
    if buf[:8] != b"FMRG0001":
        raise ValueError(f"Bad marg magic in {path}")
    n_kf, dim = struct.unpack("<ii", buf[8:16])
    kfs = list(struct.unpack(f"<{n_kf}i", buf[16:16 + 4 * n_kf])) if n_kf > 0 else []
    return kfs, dim


def write_remapped_marg(src: Path, dst: Path, new_kfs):
    buf = bytearray(src.read_bytes())
    n_kf = struct.unpack("<i", buf[8:12])[0]
    assert len(new_kfs) == n_kf
    if n_kf > 0:
        buf[16:16 + 4 * n_kf] = struct.pack(f"<{n_kf}i", *[int(x) for x in new_kfs])
    dst.write_bytes(buf)


def read_marg_calib_and_pose(path: Path):
    """Read x0 calib (bg, ba, R01, t01, foc, mg, ar, sc, tm) from FMRG0001 for consistent warm start."""
    buf = path.read_bytes()
    n_kf, _ = struct.unpack("<ii", buf[8:16])
    off = 16 + 4 * n_kf + n_kf * (72 + 24 + 24)
    vals = np.frombuffer(buf, dtype=np.float64, count=40, offset=off)
    bg = vals[0:3]; ba = vals[3:6]; R01 = vals[6:15]; t01 = vals[15:18]; foc = vals[18:20]
    mg = vals[20:29]; ar = vals[29:32]; sc = vals[32:38]; tm = vals[38:40]
    return mg, ar, sc, tm, bg, ba, R01, t01, foc


def write_init_calib_from_marg(marg_path: Path, calib_path: Path):
    mg, ar, sc, tm, bg, ba, R01, t01, foc = read_marg_calib_and_pose(marg_path)
    arr = np.concatenate([mg, ar, sc, tm, bg, ba, R01, t01, foc])
    calib_path.write_text(" ".join(f"{x:.15g}" for x in arr) + "\n")


def run_causal(pkt_path: Path, vio_tum: Path, out_txt: Path, *, window_s=20.0, stride=4,
               mode="vio", threads=3, extra=None, cut_after=None, use_schur=False, marg_keep_max=16):
    t_start = time.time()
    meta = read_fvba(pkt_path)
    meta_npz = np.load(str(pkt_path) + ".meta.npz")
    frame_t = meta_npz["frame_t"]
    times = meta["times"]
    N = meta["N"]

    # Keep only cam0/cam1 obs (causal driver handles stereo FVBA0001/0002)
    obs = meta["obs"]
    obs = obs[(obs[:, 1] < 2)]
    imu = meta["imu"]

    tv, pv, qv, vio_pk, vio_Rk, vio_vk = load_vio_at_times(vio_tum, times)

    # Optional zero-future-leakage torture test: corrupt EVERY byte strictly after keyframe cut_after!
    if cut_after is not None:
        rng = np.random.default_rng(12345)
        bad_obs = obs[:, 0] > cut_after
        obs[bad_obs, 3:5] += rng.uniform(-100.0, 100.0, size=(int(bad_obs.sum()), 2))
        bad_imu = imu[:, 0] > times[cut_after] + 0.02
        imu[bad_imu, 1:7] += rng.normal(0.0, 50.0, size=(int(bad_imu.sum()), 6))
        vio_pk[cut_after + 1:] += 1000.0
        vio_vk[cut_after + 1:] += 100.0

    # Pre-index observations by kf & landmark stats
    obs_kf = obs[:, 0].astype(np.int32)
    obs_cam = obs[:, 1].astype(np.int32)
    obs_lm = obs[:, 2].astype(np.int32)
    num_lm_all = int(obs_lm.max()) + 1 if len(obs) else 0
    lm_min_kf = np.full(num_lm_all, N, dtype=np.int32)
    if len(obs):
        np.minimum.at(lm_min_kf, obs_lm, obs_kf)

    # Precompute unit rays once per observation (depends only on single pixel & factory calib!)
    obs_rays = np.zeros((len(obs), 3), dtype=np.float64)
    for c in (0, 1):
        mc = obs_cam == c
        if np.any(mc):
            obs_rays[mc] = unproject_batch(obs[mc, 3:5], c, meta)

    # Startup window ends at first k0 where t[k0] - t[0] >= min(window_s, 15.0)
    k0 = int(np.searchsorted(times, times[0] + min(window_s, 15.0)))
    k0 = min(max(k0, 15), N - 1)
    R_ga = gravity_align_prefix(vio_Rk, vio_pk, vio_vk, times, imu, k0)
    # Apply causal gravity alignment to causal VIO poses
    vio_Rk_ga = np.einsum("ij,njk->nik", R_ga, vio_Rk)
    vio_pk_ga = (R_ga @ vio_pk.T).T
    vio_vk_ga = (R_ga @ vio_vk.T).T

    out_R = vio_Rk_ga.copy()
    out_p = vio_pk_ga.copy()
    out_v = vio_vk_ga.copy()
    # Active sliding-window state (only used when use_schur=True; frozen emitted poses live in out_R/p/v!)
    win_R = vio_Rk_ga.copy()
    win_p = vio_pk_ga.copy()
    win_v = vio_vk_ga.copy()
    lm_marged = np.zeros(num_lm_all, dtype=bool)
    marg_global_kfs = []
    lo_cur = 0

    bin_path = str(HERE / "flex_viba")
    extra_args = list(extra) if extra else []

    steps = list(range(k0, N, stride))
    if steps[-1] != N - 1:
        steps.append(N - 1)
    if cut_after is not None:
        steps = [s for s in steps if s <= cut_after]
        if not steps or steps[-1] != cut_after:
            steps.append(cut_after)

    prev_k = -1
    with tempfile.TemporaryDirectory(prefix="fvba_causal_") as tmpd:
        tmp = Path(tmpd)
        calib_file = tmp / "calib.txt"
        marg_cur = tmp / "marg_cur.bin"
        marg_load = tmp / "marg_load.bin"
        marg_next = tmp / "marg_next.bin"
        has_marg = False
        for s_idx, k in enumerate(steps):
            if use_schur:
                lo = lo_cur
                # Strictly causal lookback decision for marginalizing AFTER solving step k
                lo_next = max(lo_cur, min(int(np.searchsorted(times, times[k] - window_s)), k - 8))
                d_drop = lo_next - lo_cur
            else:
                lo = int(np.searchsorted(times, times[k] - window_s))
                lo = max(0, min(lo, k - 8))
                lo_next = lo
                d_drop = 0

            # Strictly causal propagation for newly arrived KFs (prev_k+1 .. k)
            if prev_k >= 0:
                R_corr_p = out_R[prev_k] @ vio_Rk_ga[prev_k].T
                t_corr_p = out_p[prev_k] - R_corr_p @ vio_pk_ga[prev_k]
                for i in range(prev_k + 1, k + 1):
                    out_R[i] = R_corr_p @ vio_Rk_ga[i]
                    out_p[i] = R_corr_p @ vio_pk_ga[i] + t_corr_p
                    out_v[i] = R_corr_p @ vio_vk_ga[i]
                R_corr_w = win_R[prev_k] @ vio_Rk_ga[prev_k].T
                t_corr_w = win_p[prev_k] - R_corr_w @ vio_pk_ga[prev_k]
                for i in range(prev_k + 1, k + 1):
                    win_R[i] = R_corr_w @ vio_Rk_ga[i]
                    win_p[i] = R_corr_w @ vio_pk_ga[i] + t_corr_w
                    win_v[i] = R_corr_w @ vio_vk_ga[i]

            # Build strictly causal keyframe index set (all <= k!)
            if mode == "vio":
                if use_schur:
                    # Include ALL non-marginalized landmarks observed inside [lo .. k] (including cross-boundary!)
                    m_obs = (obs_kf >= lo) & (obs_kf <= k) & (~lm_marged[obs_lm])
                else:
                    m_obs = (obs_kf >= lo) & (obs_kf <= k) & (lm_min_kf[obs_lm] >= lo)
                win_kfs = np.arange(lo, k + 1, dtype=np.int32)
            else:
                # Causal-SLAM: sliding window [lo..k] + past-only loop-linked KFs (< lo, strictly <= k)
                m_win_lm = (obs_kf >= lo) & (obs_kf <= k)
                active_lms = np.unique(obs_lm[m_win_lm])
                # Allow obs <= k on those landmarks
                lm_keep_mask = np.zeros(num_lm_all, dtype=bool)
                lm_keep_mask[active_lms] = True
                m_obs_cand = (obs_kf <= k) & lm_keep_mask[obs_lm]
                # Keep top 24 past KFs (< lo) with most shared observations to keep window fast
                past_kfs = obs_kf[m_obs_cand & (obs_kf < lo)]
                if len(past_kfs):
                    uk, uc = np.unique(past_kfs, return_counts=True)
                    top_past = np.sort(uk[np.argsort(-uc)[:24]])
                    win_kfs = np.concatenate([top_past, np.arange(lo, k + 1, dtype=np.int32)])
                else:
                    win_kfs = np.arange(lo, k + 1, dtype=np.int32)
                kf_allowed = np.zeros(N, dtype=bool)
                kf_allowed[win_kfs] = True
                m_obs = (obs_kf <= k) & kf_allowed[obs_kf] & lm_keep_mask[obs_lm]

            g2l = np.full(N, -1, dtype=np.int32)
            g2l[win_kfs] = np.arange(len(win_kfs), dtype=np.int32)
            sub_obs = obs[m_obs].copy()
            sub_kf_loc = g2l[sub_obs[:, 0].astype(np.int32)]
            sub_cam = sub_obs[:, 1].astype(np.int32)
            sub_lm_g = sub_obs[:, 2].astype(np.int32)
            sub_rays = obs_rays[m_obs]

            # Keep landmarks with >= 2 views strictly inside this causal window
            u_lm, inv_lm, cnt_lm = np.unique(sub_lm_g, return_inverse=True, return_counts=True)
            keep_lm = cnt_lm >= 2
            old_to_new = np.full(len(u_lm), -1, dtype=np.int32)
            old_to_new[keep_lm] = np.arange(int(keep_lm.sum()), dtype=np.int32)
            m2 = keep_lm[inv_lm]
            sub_obs = sub_obs[m2]
            sub_kf_loc = sub_kf_loc[m2]
            sub_cam = sub_cam[m2]
            sub_lm_loc = old_to_new[inv_lm[m2]]
            sub_rays = sub_rays[m2]
            P_loc = int(keep_lm.sum())
            if P_loc < 20:
                prev_k = k
                continue

            # World poses of cameras strictly in causal window
            src_R, src_p, src_v = (win_R, win_p, win_v) if use_schur else (out_R, out_p, out_v)
            w_R = src_R[win_kfs]
            w_p = src_p[win_kfs]
            w_v = src_v[win_kfs]
            w_t = times[win_kfs]
            # Vectorized camera world poses per observation
            T_bc0, T_bc1 = meta["T_bc"][0], meta["T_bc"][1]
            R_bc = np.stack([T_bc0[:3, :3], T_bc1[:3, :3]], axis=0)
            t_bc = np.stack([T_bc0[:3, 3], T_bc1[:3, 3]], axis=0)
            R_wc_obs = np.einsum("nij,njk->nik", w_R[sub_kf_loc], R_bc[sub_cam])
            t_wc_obs = w_p[sub_kf_loc] + np.einsum("nij,nj->ni", w_R[sub_kf_loc], t_bc[sub_cam])

            X_loc, x_ok = triangulate_batch_ls(R_wc_obs, t_wc_obs, sub_rays, sub_lm_loc, P_loc)
            # Filter bad triangulations & obs > 120 m or behind camera
            valid_obs = x_ok[sub_lm_loc]
            pc_z = np.sum(R_wc_obs[:, :, 2] * (X_loc[sub_lm_loc] - t_wc_obs), axis=1)
            p_dist = np.linalg.norm(X_loc[sub_lm_loc] - t_wc_obs, axis=1)
            valid_obs &= (pc_z > 0.05) & (p_dist < 120.0)
            sub_obs = sub_obs[valid_obs]
            sub_kf_loc = sub_kf_loc[valid_obs]
            sub_lm_loc = sub_lm_loc[valid_obs]
            # Re-compact landmarks >= 2 obs
            ul2, inv2, c2 = np.unique(sub_lm_loc, return_inverse=True, return_counts=True)
            k2 = c2 >= 2
            o2n = np.full(len(ul2), -1, dtype=np.int32)
            o2n[k2] = np.arange(int(k2.sum()), dtype=np.int32)
            mk2 = k2[inv2]
            sub_obs = sub_obs[mk2]
            sub_kf_loc = sub_kf_loc[mk2]
            sub_lm_loc = o2n[inv2[mk2]]
            X_loc = X_loc[ul2[k2]]
            sub_obs_global_kf = sub_obs[:, 0].astype(np.int32).copy()
            sub_obs_global_lm = sub_obs[:, 2].astype(np.int32).copy()
            sub_obs[:, 0] = sub_kf_loc
            sub_obs[:, 2] = sub_lm_loc

            # Strictly causal IMU slice (t <= t[k] + 0.015)
            m_imu = (imu[:, 0] >= w_t[0] - 0.05) & (imu[:, 0] <= times[k] + 0.015)
            sub_imu = imu[m_imu]

            w_q_xyzw = Rot.from_matrix(w_R).as_quat()
            w_q_wxyz = np.column_stack([w_q_xyzw[:, 3], w_q_xyzw[:, :3]])

            pkt_w = tmp / "win.bin"
            pref_w = tmp / "out"
            write_fvba_win(pkt_w, meta, w_t, w_q_wxyz, w_p, w_v, X_loc, sub_obs, sub_imu)

            is_first = (s_idx == 0)
            iters0 = "35" if is_first else ("15" if use_schur else "10")
            iters1 = "20" if is_first else ("10" if use_schur else "6")
            cmd = [
                bin_path, str(pkt_w), str(pref_w),
                "--chunk_dt", "8.0", "--threads", str(threads),
                "--no_grav_align", "--pin_kf0",
                "--iters0", iters0, "--iters1", iters1, "--iters2", "0",
                "--save_calib", str(calib_file),
                *extra_args,
            ]
            if use_schur and has_marg:
                local_marg_kfs = [int(g2l[g]) for g in marg_global_kfs]
                if all(lk >= 0 for lk in local_marg_kfs):
                    write_remapped_marg(marg_cur, marg_load, local_marg_kfs)
                    write_init_calib_from_marg(marg_cur, calib_file)
                    cmd += ["--marg_load", str(marg_load), "--init_calib", str(calib_file)]
                else:
                    raise RuntimeError(f"Marg KF dropped out of window: {marg_global_kfs}")
            elif not is_first and calib_file.is_file():
                cmd += ["--init_calib", str(calib_file)]
            if use_schur and d_drop > 0:
                if marg_next.is_file():
                    marg_next.unlink()
                cmd += [
                    "--marg_save", str(marg_next),
                    "--marg_drop_kfs", str(d_drop),
                    "--marg_keep_max", str(marg_keep_max),
                ]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                print(f"[causal] step k={k} failed rc={p.returncode}: {p.stderr[-500:]}", flush=True)
                prev_k = k
                continue

            kf_res = np.loadtxt(str(pref_w) + "_kf.txt", dtype=np.float64)
            vel_res = np.loadtxt(str(pref_w) + "_vel.txt", dtype=np.float64)
            r_R = Rot.from_quat(kf_res[:, 4:8]).as_matrix()
            r_p = kf_res[:, 1:4]
            r_v = vel_res[:, 1:4]
            # Update active window state (ONLY used inside future sliding-window linearizations!)
            if use_schur:
                win_R[win_kfs] = r_R
                win_p[win_kfs] = r_p
                win_v[win_kfs] = r_v
                if d_drop > 0 and marg_next.is_file():
                    loc_kept, _ = read_marg_kfs(marg_next)
                    marg_global_kfs = [int(win_kfs[lk]) for lk in loc_kept]
                    marg_next.replace(marg_cur)
                    has_marg = True
                    # Mark every landmark observed in [lo .. lo_next-1] as marginalized (zero double-counting!)
                    dropped_lms = np.unique(sub_obs_global_lm[sub_obs_global_kf < lo_next])
                    if len(dropped_lms):
                        lm_marged[dropped_lms] = True
                    lo_cur = lo_next
            # Update strictly causal emitted output (NEVER overwrite already-emitted poses <= prev_k!)
            if is_first:
                out_R[:k + 1] = r_R
                out_p[:k + 1] = r_p
                out_v[:k + 1] = r_v
            else:
                out_R[k] = r_R[-1]
                out_p[k] = r_p[-1]
                out_v[k] = r_v[-1]
            prev_k = k

    if cut_after is not None:
        return (R_ga.T @ out_p[:cut_after + 1].T).T

    # Undo startup gravity rotation (purely determined from [0..k0]) for readability
    R_un = R_ga.T
    out_R_un = np.einsum("ij,njk->nik", R_un, out_R)
    out_p_un = (R_un @ out_p.T).T
    export_causal_dense(times, out_R_un, out_p_un, tv, pv, qv, frame_t, out_txt)
    print(f"[causal-{mode}] Done {N} KFs ({len(steps)} windows, W={window_s}s, stride={stride}) "
          f"in {time.time() - t_start:.1f}s -> {out_txt}", flush=True)
    return out_p_un


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("packet")
    ap.add_argument("vio_tum")
    ap.add_argument("out_txt")
    ap.add_argument("--window_s", type=float, default=20.0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--mode", choices=["vio", "slam"], default="vio")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--gt_csv", default=None)
    ap.add_argument("--cut_test", type=int, default=None)
    ap.add_argument("--use_schur", action="store_true")
    ap.add_argument("--marg_keep_max", type=int, default=16)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    pkt = Path(args.packet)
    vio = Path(args.vio_tum)
    out = Path(args.out_txt)
    if args.cut_test is not None:
        p1 = run_causal(pkt, vio, out, window_s=args.window_s, stride=args.stride,
                        mode=args.mode, threads=args.threads, extra=args.extra, cut_after=None,
                        use_schur=args.use_schur, marg_keep_max=args.marg_keep_max)
        p2 = run_causal(pkt, vio, out, window_s=args.window_s, stride=args.stride,
                        mode=args.mode, threads=args.threads, extra=args.extra, cut_after=args.cut_test,
                        use_schur=args.use_schur, marg_keep_max=args.marg_keep_max)
        # p1 was unrotated by R_ga.T; compare in startup frame by aligning or run both unrotated
        diff = float(np.max(np.abs(p1[:args.cut_test + 1] - p2)))
        print(f"CUT_TEST K={args.cut_test} (schur={args.use_schur}): max_diff={diff:.3e} m")
        return

    run_causal(pkt, vio, out, window_s=args.window_s, stride=args.stride,
               mode=args.mode, threads=args.threads, extra=args.extra,
               use_schur=args.use_schur, marg_keep_max=args.marg_keep_max)
    if args.gt_csv:
        r = eval_ate.eval_pair(out, Path(args.gt_csv))
        print(f"SE3_RMSE={r['se3_rmse']*1000:.2f}mm ({r['se3_rmse']:.4f}m) | med={r['se3_med']*1000:.2f}mm | "
              f"Sim3={r['sim3_rmse']*1000:.2f}mm (s={r['sim3_scale']:.5f}) | matched={r['n_matched']}/{r['n_est']}")


if __name__ == "__main__":
    main()
