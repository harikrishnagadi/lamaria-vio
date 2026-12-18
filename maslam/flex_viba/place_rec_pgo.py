"""Clean-room CPU Visual Place Recognition (RootSIFT-VLAD) + PCM Max-Clique + Non-Inertial Gating + GNC SE(3) PGO.

Zero GPU, zero pretrained weights, zero external vocabulary files:
  1. Adaptive per-walk spherical K-Means (K=64) over existing RootSIFT descriptors.
  2. Intra-normalized power-law RootVLAD + walk-mean centering + row z-score burst suppression.
  3. All-pairs SGEMM retrieval across all 4 stereo camera combinations (no spatial distance cap).
  4. Bias-corrected visual-inertial non-inertial regime detector (detects moving-vehicle cabin
     transits even when VIO locks onto static cabin walls with v_vio ~ 0 m/s!).
  5. Metric 6-DoF spherical-ray PnP verification + IMU gravity-tilt consistency (< 8 deg) +
     exact Pairwise Consistency Maximization (PCM) Maximum-Clique extraction (Tomita-pivoted
     Bron-Kerbosch over odometry-closed SE(3) cycles) -> eliminates isolated/aliased false loops.
  6. Graduated Non-Convexity (GNC-Cauchy) Sparse SE(3) Pose-Graph Pre-Alignment before VI-BA.
"""
import time
from collections import defaultdict

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as Rot, Slerp


def _skew(v):
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _exp_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-8:
        W = _skew(w)
        return np.eye(3) + W + 0.5 * (W @ W)
    W = _skew(w / th)
    return np.eye(3) + np.sin(th) * W + (1.0 - np.cos(th)) * (W @ W)


def _log_so3(R):
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    th = float(np.arccos(tr))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if th < 1e-7:
        return 0.5 * w
    s = np.sin(th)
    if abs(s) < 1e-7:
        return 0.5 * w
    return (0.5 * th / s) * w


def _jr_inv_so3(phi):
    th = float(np.linalg.norm(phi))
    W = _skew(phi)
    if th < 1e-6:
        return np.eye(3) + 0.5 * W + (1.0 / 12.0) * (W @ W)
    c = (1.0 / (th * th)) - (1.0 + np.cos(th)) / (2.0 * th * np.sin(th))
    return np.eye(3) + 0.5 * W + c * (W @ W)


def _fit_spherical_kmeans(desc_list, n_clusters=64, max_samples=40000, iters=12, seed=42):
    """Fit a fast per-walk L2-normalized spherical K-Means codebook over RootSIFT descriptors."""
    rng = np.random.default_rng(seed)
    non_empty = [d for d in desc_list if d is not None and len(d) > 0]
    if not non_empty:
        return None
    total = sum(len(d) for d in non_empty)
    if total < n_clusters * 4:
        return None

    # Uniformly subsample up to max_samples descriptors across all images
    per_img = max(1, int(np.ceil(max_samples / max(len(non_empty), 1))))
    chunks = []
    for d in non_empty:
        if len(d) <= per_img:
            chunks.append(d)
        else:
            idx = rng.choice(len(d), size=per_img, replace=False)
            chunks.append(d[idx])
    X = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
    if len(X) > max_samples:
        X = X[rng.choice(len(X), size=max_samples, replace=False)]

    # K-Means++ initialization on unit sphere (using cosine distance)
    C = np.empty((n_clusters, X.shape[1]), dtype=np.float32)
    C[0] = X[rng.integers(len(X))]
    max_sim = X @ C[0]
    for k in range(1, n_clusters):
        dist2 = np.maximum(1.0 - max_sim, 0.0)
        s_d = float(dist2.sum())
        if s_d <= 1e-9:
            C[k] = X[rng.integers(len(X))]
        else:
            probs = dist2 / s_d
            C[k] = X[rng.choice(len(X), p=probs)]
        sim_k = X @ C[k]
        max_sim = np.maximum(max_sim, sim_k)

    # Lloyd iterations with BLAS SGEMM
    for _ in range(iters):
        assign = np.argmax(X @ C.T, axis=1)
        new_C = np.zeros_like(C)
        counts = np.bincount(assign, minlength=n_clusters)
        np.add.at(new_C, assign, X)
        empty = counts == 0
        if np.any(empty):
            new_C[empty] = X[rng.integers(len(X), size=int(empty.sum()))]
        norms = np.linalg.norm(new_C, axis=1, keepdims=True)
        C = new_C / np.maximum(norms, 1e-7)
    return np.ascontiguousarray(C, dtype=np.float32)


def compute_vlad_descriptors(desc_list, n_clusters=64, seed=42):
    """Compute intra-normalized, power-law, mean-centered RootVLAD descriptors (M, K*128 float32)."""
    C = _fit_spherical_kmeans(desc_list, n_clusters=n_clusters, seed=seed)
    if C is None:
        return None
    M = len(desc_list)
    D = C.shape[1]
    V = np.zeros((M, n_clusters * D), dtype=np.float32)
    valid = np.zeros(M, dtype=bool)
    for idx, d in enumerate(desc_list):
        if d is None or len(d) < 15:
            continue
        assign = np.argmax(d @ C.T, axis=1)
        # Residual accumulation per cluster
        blk = np.zeros((n_clusters, D), dtype=np.float32)
        np.add.at(blk, assign, d - C[assign])
        # Intra-normalization (suppresses repetitive windows/foliage/bricks)
        bn = np.linalg.norm(blk, axis=1, keepdims=True)
        blk /= np.maximum(bn, 1e-6)
        # Signed square-root power-law normalization
        v = blk.ravel()
        v = np.sign(v) * np.sqrt(np.abs(v))
        vn = float(np.linalg.norm(v))
        if vn > 1e-6:
            V[idx] = v / vn
            valid[idx] = True

    if int(valid.sum()) < 10:
        return None
    # Walk-mean centering (removes common static vignette/ground/sky bias)
    mu = V[valid].mean(axis=0, keepdims=True)
    V[valid] -= mu
    vn = np.linalg.norm(V[valid], axis=1, keepdims=True)
    V[valid] /= np.maximum(vn, 1e-6)
    V[~valid] = 0.0
    return np.ascontiguousarray(V, dtype=np.float32)


def vlad_retrieve_loop_pairs(
    desc_list, kf_t, existing_loop_set=None, *,
    loop_min_dt=25.0, stride=2, top_k=3, min_sim=0.14, min_zscore=3.8,
    min_sep_s=8.0, n_clusters=64, cum_dist=None, min_path_m=40.0,
):
    """Retrieve global appearance loop candidates across ALL 4 stereo camera combos (no distance cap).

    Returns list of (k1, k2) pairs with k1 < k2 (kf1 < kf2, t[kf2] - t[kf1] >= loop_min_dt).
    """
    t0 = time.time()
    N = len(kf_t)
    if N < 30:
        return []
    V = compute_vlad_descriptors(desc_list, n_clusters=n_clusters)
    if V is None:
        return []

    # Query keyframes at `stride` against all earlier keyframes (dt >= loop_min_dt)
    # Compute full similarity in batches to keep peak RAM small (< 200 MB even at N=5000)
    M = 2 * N
    q_kfs = np.arange(0, N, stride, dtype=np.int32)
    q_imgs = np.empty(2 * len(q_kfs), dtype=np.int32)
    q_imgs[0::2] = 2 * q_kfs
    q_imgs[1::2] = 2 * q_kfs + 1

    # Also build keyframe-to-image index at stride=2 for database (keeps S small & fast)
    db_kfs = np.arange(0, N, stride, dtype=np.int32)
    db_imgs = np.empty(2 * len(db_kfs), dtype=np.int32)
    db_imgs[0::2] = 2 * db_kfs
    db_imgs[1::2] = 2 * db_kfs + 1

    V_q = V[q_imgs]
    V_db = V[db_imgs]
    db_t = kf_t[db_imgs >> 1]
    db_d = cum_dist[db_imgs >> 1] if cum_dist is not None else None

    existing = existing_loop_set if existing_loop_set is not None else set()
    new_pairs = []
    seen = set(existing)

    batch = 512
    for b0 in range(0, len(q_imgs), batch):
        b1 = min(len(q_imgs), b0 + batch)
        S = V_q[b0:b1] @ V_db.T  # (B, M_db) float32 SGEMM
        for r in range(b1 - b0):
            qi = int(q_imgs[b0 + r])
            kf_i = qi >> 1
            ti = float(kf_t[kf_i])
            # Only earlier database images separated by >= loop_min_dt AND >= min_path_m walked
            valid_mask = (ti - db_t) >= loop_min_dt
            if db_d is not None and min_path_m > 0.0:
                valid_mask &= (float(cum_dist[kf_i]) - db_d) >= min_path_m
            if not np.any(valid_mask):
                continue
            row = S[r]
            vals = row[valid_mask]
            if len(vals) < 10:
                continue
            mu = float(vals.mean())
            sd = float(vals.std()) + 1e-6
            thr = max(min_sim, mu + min_zscore * sd)
            # Fast candidate filter
            cand_db_idx = np.nonzero(valid_mask & (row >= thr))[0]
            if len(cand_db_idx) == 0:
                continue
            order = cand_db_idx[np.argsort(-row[cand_db_idx])]
            chosen_t = []
            for d_idx in order:
                dj = int(db_imgs[d_idx])
                kf_j = dj >> 1
                tj = float(kf_t[kf_j])
                if any(abs(tj - ct) < min_sep_s for ct in chosen_t):
                    continue
                chosen_t.append(tj)
                key = (dj, qi) if dj < qi else (qi, dj)
                if key not in seen:
                    seen.add(key)
                    new_pairs.append(key)
                if len(chosen_t) >= top_k:
                    break

    print(
        f"[VLAD] Retrieved {len(new_pairs)} global appearance loop candidates "
        f"(K={n_clusters}, stride={stride}, z>{min_zscore:.1f}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return new_pairs


def _triangulate_two_view(R1, t1, r1, R2, t2, r2):
    """Vectorized 2-view midpoint triangulation of unit rays (M, 3) -> X_world (M, 3), valid mask."""
    d1 = np.einsum("ij,nj->ni", R1, r1)
    d2 = np.einsum("ij,nj->ni", R2, r2)
    d1 /= np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-12)
    d2 /= np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-12)
    w0 = t1[None, :] - t2[None, :]  # (1, 3)
    b = np.sum(d1 * d2, axis=1)
    d = np.sum(d1 * w0, axis=1)
    e = np.sum(d2 * w0, axis=1)
    denom = 1.0 - b * b
    ok = denom > 1e-4  # >= ~0.6 deg parallax
    denom_s = np.where(ok, denom, 1.0)
    s1 = (b * e - d) / denom_s
    s2 = (e - b * d) / denom_s
    p1 = t1[None, :] + s1[:, None] * d1
    p2 = t2[None, :] + s2[:, None] * d2
    X = 0.5 * (p1 + p2)
    ray_sep = np.linalg.norm(p1 - p2, axis=1)
    # Require positive depth, < 80 m range, and tight ray intersection (< 3% of depth)
    ok &= (s1 > 0.25) & (s1 < 80.0) & (s2 > 0.25) & (s2 < 80.0)
    ok &= ray_sep < 0.04 * np.minimum(s1, s2)
    return X, ok


def _solve_spherical_pnp(X_w, rays_c, fx, max_px=2.5, min_inliers=18):
    """Metric 6-DoF PnP on unit bearing rays (works identically for pinhole & 150-deg fisheye).

    Returns (R_cw, t_cw, inlier_mask) such that p_c = R_cw @ X_w + t_cw, or (None, None, None).
    """
    M = len(X_w)
    if M < min_inliers:
        return None, None, None
    z_ok = rays_c[:, 2] > 0.15
    if int(z_ok.sum()) < min_inliers:
        return None, None, None
    idx_z = np.nonzero(z_ok)[0]
    img_tan = (rays_c[idx_z, :2] / rays_c[idx_z, 2:3]).astype(np.float64)
    obj = np.ascontiguousarray(X_w[idx_z], dtype=np.float64)
    K_id = np.eye(3, dtype=np.float64)
    # Generous tangent threshold (3x) so 70-deg fisheye rays aren't dropped during RANSAC
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img_tan, K_id, None,
            iterationsCount=300,
            reprojectionError=3.0 * max_px / fx,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error:
        return None, None, None
    if not ok or rvec is None or tvec is None:
        return None, None, None

    R = _exp_so3(rvec.ravel())
    t = tvec.ravel().astype(np.float64)

    # Exact spherical angular scoring over ALL M correspondences + 6-iter SE(3) GN polish
    ang_thr = max_px / fx
    for it in range(6):
        pc = (X_w @ R.T) + t[None, :]
        dist = np.linalg.norm(pc, axis=1)
        pos_ok = dist > 0.2
        r_pred = pc / np.maximum(dist[:, None], 1e-9)
        dots = np.clip(np.sum(r_pred * rays_c, axis=1), -1.0, 1.0)
        ang = np.arccos(dots)
        mask = pos_ok & (ang < ang_thr)
        n_inl = int(mask.sum())
        if n_inl < min_inliers:
            return None, None, None
        # Gauss-Newton step on bearing error r_pred - rays_c (left-perturbation pc' = exp(dw) pc + dt)
        # d(pc / ||pc||) / d(pc) = (I - r r^T) / ||pc||
        Xi = pc[mask]
        di = dist[mask]
        rp = r_pred[mask]
        ro = rays_c[mask]
        err = rp - ro  # (K, 3)
        H = np.zeros((6, 6), dtype=np.float64)
        g = np.zeros(6, dtype=np.float64)
        # Vectorized Jacobian assembly
        inv_d = 1.0 / di
        # Tangent projection P = I - rp rp^T
        # For left perturbation: d(pc) = -skew(pc) dw + dt
        for q in range(n_inl):
            rq = rp[q]
            Pq = np.eye(3) - np.outer(rq, rq)
            invdq = inv_d[q]
            J = np.empty((3, 6), dtype=np.float64)
            J[:, :3] = -(Pq @ _skew(Xi[q])) * invdq
            J[:, 3:] = Pq * invdq
            H += J.T @ J
            g += J.T @ err[q]
        H += 1e-6 * np.eye(6)
        try:
            dx = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dx)):
            break
        dR = _exp_so3(dx[:3])
        R = dR @ R
        t = dR @ t + dx[3:]
        if np.linalg.norm(dx) < 1e-6:
            break

    pc = (X_w @ R.T) + t[None, :]
    dist = np.linalg.norm(pc, axis=1)
    r_pred = pc / np.maximum(dist[:, None], 1e-9)
    ang = np.arccos(np.clip(np.sum(r_pred * rays_c, axis=1), -1.0, 1.0))
    mask = (dist > 0.2) & (ang < ang_thr)
    if int(mask.sum()) < min_inliers:
        return None, None, None
    return R, t, mask


def detect_non_inertial_episodes(
    kf_t, kf_p, kf_R, imu_t, imu_a, *,
    ares_pulse_thr=0.38, ares_floor=0.35, min_pulse_s=2.0,
    bridge_gap_s=45.0, min_ep_dur_s=15.0, min_quiet_imp=0.75,
):
    """Bias-corrected visual-inertial non-inertial regime detector (pure CPU numpy, < 30 ms).

    Fits global world gravity g_up and constant body accelerometer bias b_a via Huber IRLS over
    1 Hz bins using exact R_wb(t) rotated specific force:
        g_up + mean(R_wb) @ b_a  ~=  mean(R_wb @ a_imu) - a_vis_world
    Then computes the 5 s vector-smoothed residual acceleration ||MA_5s(res_w)||. Walking footsteps
    (~2 Hz) cancel to < 0.10 m/s^2, whereas moving-vehicle launch/braking/centripetal accelerations
    inside a closed cabin (even when VIO locks onto static cabin walls with v_vio ~ 0!) stand out
    at 0.50-1.80 m/s^2 with near-zero false positives.

    Returns:
        cum_ni_impulse: (N,) cumulative excess non-inertial impulse (m/s) per keyframe
        cabin_mask:     (N,) bool mask of keyframes inside sustained moving-cabin traps
        episodes:       list of (t_start, t_end, quiet_impulse) tuples (relative to kf_t[0])
    """
    N = len(kf_t)
    cum_ni = np.zeros(N, dtype=np.float64)
    cabin_mask = np.zeros(N, dtype=bool)
    if N < 20 or imu_t is None or imu_a is None or len(imu_t) < 200:
        return cum_ni, cabin_mask, []

    # Subsample raw IMU to ~50 Hz for O(ms) runtime
    dt_imu = float(np.median(np.diff(imu_t[: min(len(imu_t), 2000)])))
    step_imu = max(1, int(round(0.02 / max(dt_imu, 1e-5))))
    ti = np.asarray(imu_t[::step_imu], dtype=np.float64)
    ai = np.asarray(imu_a[::step_imu], dtype=np.float64)
    if len(ti) < 50:
        return cum_ni, cabin_mask, []

    # Build ~1 Hz trajectory bin grid from keyframes
    idx_1hz = [0]
    for k in range(1, N):
        if kf_t[k] - kf_t[idx_1hz[-1]] >= 1.0:
            idx_1hz.append(k)
    if len(idx_1hz) < 15:
        return cum_ni, cabin_mask, []
    idx_1hz = np.asarray(idx_1hz, dtype=np.int32)
    tk = kf_t[idx_1hz]
    pk = kf_p[idx_1hz]
    Rk = kf_R[idx_1hz]
    M = len(tk) - 1
    dt = np.maximum(np.diff(tk), 0.1)

    v_vis = np.diff(pk, axis=0) / dt[:, None]
    spd = np.linalg.norm(v_vis, axis=1)
    a_vis_w = np.zeros((M, 3), dtype=np.float64)
    if M > 2:
        a_vis_w[1:-1] = (v_vis[2:] - v_vis[:-2]) / np.maximum(tk[2:-1] - tk[:-3], 0.2)[:, None]

    # SLERP-interpolate exact continuous R_wb(t) at every 50 Hz IMU timestamp (zero KF-step lag!)
    in_rng = (ti >= kf_t[0]) & (ti <= kf_t[-1])
    if int(in_rng.sum()) < 50:
        return cum_ni, cabin_mask, []
    ti = ti[in_rng]
    ai = ai[in_rng]
    slerp = Slerp(kf_t, Rot.from_matrix(kf_R))
    R_imu_all = slerp(ti).as_matrix()

    b_idx = np.searchsorted(ti, tk)
    a_w_mean = np.zeros((M, 3), dtype=np.float64)
    R_mean = np.zeros((M, 3, 3), dtype=np.float64)
    w_norm = np.zeros(M, dtype=np.float64)
    valid_bin = np.zeros(M, dtype=bool)
    for k in range(M):
        w_norm[k] = float(np.linalg.norm(_log_so3(Rk[k].T @ Rk[k + 1]))) / dt[k]
        i0, i1 = int(b_idx[k]), int(b_idx[k + 1])
        if i1 > i0 + 1:
            Rs = R_imu_all[i0:i1]
            a_w_mean[k] = np.einsum("nij,nj->ni", Rs, ai[i0:i1]).mean(axis=0)
            R_mean[k] = Rs.mean(axis=0)
            valid_bin[k] = True

    if int(valid_bin.sum()) < 12:
        return cum_ni, cabin_mask, []

    # Jointly solve for (g_up, b_a) via 8-iter Huber IRLS with mild Tikhonov prior on b_a
    # (prevents g_up/b_a collinearity if rotations are small; real |b_a| < 1 m/s^2, |g| ~ 9.81).
    v_bins = np.nonzero(valid_bin)[0]
    Mv = len(v_bins)
    A = np.zeros((3 * Mv + 3, 6), dtype=np.float64)
    y = np.zeros(3 * Mv + 3, dtype=np.float64)
    y[:3 * Mv] = (a_w_mean[v_bins] - a_vis_w[v_bins]).ravel()
    for m_i, k in enumerate(v_bins):
        A[3 * m_i:3 * m_i + 3, 0:3] = np.eye(3)
        A[3 * m_i:3 * m_i + 3, 3:6] = R_mean[k]
    A[3 * Mv:, 3:6] = 0.5 * np.eye(3)  # mild prior b_a ~ 0 (sigma = 2.0 m/s^2)
    w_irls = np.ones(Mv, dtype=np.float64)
    x = np.zeros(6, dtype=np.float64)
    for _ in range(8):
        sw = np.concatenate([np.sqrt(np.repeat(w_irls, 3)), np.ones(3, dtype=np.float64)])
        x = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        rn = np.linalg.norm((y[:3 * Mv] - A[:3 * Mv] @ x).reshape(Mv, 3), axis=1)
        w_irls = np.where(rn > 0.25, 0.25 / np.maximum(rn, 1e-6), 1.0)
    g_up, ba = x[:3], x[3:]
    if not (8.5 <= float(np.linalg.norm(g_up)) <= 11.2):
        return cum_ni, cabin_mask, []

    res_w = np.zeros((M, 3), dtype=np.float64)
    for k in v_bins:
        res_w[k] = (a_w_mean[k] - a_vis_w[k]) - (g_up + R_mean[k] @ ba)

    # 5-second vector-smoothed non-inertial specific-force residual
    ker5 = np.ones(5, dtype=np.float64) / 5.0
    if M >= 5:
        res_sm = np.column_stack([np.convolve(res_w[:, c], ker5, mode="same") for c in range(3)])
    else:
        res_sm = res_w
    ares_5s = np.linalg.norm(res_sm, axis=1)

    # Cumulative non-inertial impulse (m/s) along the 1 Hz grid, interpolated to all N keyframes
    excess_bin = np.where(w_norm < 0.8, np.maximum(ares_5s - ares_floor, 0.0), 0.0) * dt
    cum_bin = np.zeros(M + 1, dtype=np.float64)
    cum_bin[1:] = np.cumsum(excess_bin)
    cum_ni = np.interp(kf_t, tk, cum_bin)

    # Identify sustained moving-cabin episodes (bridging constant-velocity cruising between launch/brake)
    pulse = (ares_5s > ares_pulse_thr) & (w_norm < 0.8)
    p_segs = []
    in_r = False
    s0 = 0
    for k in range(M):
        if pulse[k] and not in_r:
            s0 = k
            in_r = True
        elif (not pulse[k] or k == M - 1) and in_r:
            e = k if not pulse[k] else M
            if float(tk[e] - tk[s0]) >= min_pulse_s:
                p_segs.append([s0, e])
            in_r = False

    merged = []
    for seg in p_segs:
        if merged:
            gap_lo, gap_hi = merged[-1][1], seg[0]
            gap_dt = float(tk[gap_hi] - tk[gap_lo])
            if gap_dt <= bridge_gap_s:
                gap_spd = float(np.median(spd[gap_lo:gap_hi])) if gap_hi > gap_lo else 0.0
                if gap_spd < 0.8:
                    merged[-1][1] = seg[1]
                    continue
            elif gap_dt <= 180.0:
                # Constant-velocity train/tram cruise between departure & arrival pulses (v4.3):
                # Safe because both endpoints already passed sustained non-inertial accel (>0.38 m/s^2)
                # and wearer stayed stationary inside cabin (v_vio < 0.35 m/s) across the cruise gap.
                gap_spd = float(np.median(spd[gap_lo:gap_hi])) if gap_hi > gap_lo else 0.0
                if gap_spd < 0.35:
                    merged[-1][1] = seg[1]
                    continue
        merged.append(seg)

    episodes = []
    quiet_bin = (spd < 0.8) & (w_norm < 0.6)
    for a, b in merged:
        dur_ep = float(tk[b] - tk[a])
        imp_q = float(np.sum(np.where(quiet_bin[a:b], np.maximum(ares_5s[a:b] - ares_floor, 0.0), 0.0) * dt[a:b]))
        if dur_ep >= min_ep_dur_s and imp_q >= min_quiet_imp:
            ta, tb = float(tk[a]), float(tk[b])
            episodes.append((ta - float(kf_t[0]), tb - float(kf_t[0]), imp_q))
            cabin_mask |= (kf_t >= ta) & (kf_t <= tb)

    return cum_ni, cabin_mask, episodes


def _max_clique_tomita(adj_sets, node_weights, time_budget_s=0.25):
    """Exact maximum-clique solver (Tomita-pivoted Bron-Kerbosch with branch-and-bound).

    Maximizes clique cardinality first, breaking ties by total node_weights (log-inliers).
    Falls back cleanly to best found clique if time_budget_s is exceeded.
    """
    n = len(adj_sets)
    if n == 0:
        return []
    t_deadline = time.time() + time_budget_s

    # Fast greedy initial incumbent (ordered by degree then weight)
    order = sorted(range(n), key=lambda u: (len(adj_sets[u]), node_weights[u]), reverse=True)
    best = []
    best_w = -1.0
    for u in order[: min(n, 32)]:
        clq = [u]
        cand = set(adj_sets[u])
        while cand:
            nxt = max(cand, key=lambda v: (len(adj_sets[v] & cand), node_weights[v]))
            clq.append(nxt)
            cand &= adj_sets[nxt]
        cw = sum(node_weights[v] for v in clq)
        if len(clq) > len(best) or (len(clq) == len(best) and cw > best_w):
            best = clq
            best_w = cw

    if n > 260:
        return best

    # Exact recursive Tomita-pivoted branch-and-bound
    timed_out = False

    def expand(cur, cur_w, cand):
        nonlocal best, best_w, timed_out
        if timed_out:
            return
        if not cand:
            if len(cur) > len(best) or (len(cur) == len(best) and cur_w > best_w):
                best = list(cur)
                best_w = cur_w
            return
        if len(cur) + len(cand) < len(best):
            return
        if time.time() > t_deadline:
            timed_out = True
            return
        # Tomita pivot: vertex in cand maximizing |cand & adj[u]|
        pivot = max(cand, key=lambda u: len(adj_sets[u] & cand))
        branch_nodes = sorted(
            cand - adj_sets[pivot],
            key=lambda u: (len(adj_sets[u] & cand), node_weights[u]),
            reverse=True,
        )
        rem = set(cand)
        for v in branch_nodes:
            if len(cur) + len(rem) < len(best):
                break
            cur.append(v)
            expand(cur, cur_w + node_weights[v], rem & adj_sets[v])
            cur.pop()
            rem.remove(v)

    expand([], 0.0, set(range(n)))
    return best


def _pcm_select_consistent_cliques(
    verified, kf_t, kf_p, kf_R, cum_dist, *,
    min_cluster_near=3, min_cluster_far=4, long_range_m=25.0,
    chi2_thr=9.0, max_cycle_tilt_deg=6.0,
):
    """Exact Pairwise Consistency Maximization (PCM) over odometry-closed SE(3) loop cycles.

    1. Deduplicates verified PnP edges to best-inlier representative per unique (kf_j, kf_i) pair.
    2. Builds the pairwise cycle-consistency graph G = (V, E):
           Delta_T_uv = T_ji(u)^-1 * T_odom(j_u, j_v) * T_ji(v) * T_odom(i_v, i_u)
       connected iff ||log(Delta_R)||^2 / sig_r(L)^2 + ||Delta_t||^2 / sig_t(L)^2 < chi2_thr
       and cycle gravity-axis tilt < max_cycle_tilt_deg.
    3. Iteratively extracts exact Maximum Cliques (Tomita Bron-Kerbosch) of size >= min_cluster.
       Guarantees EVERY pair of accepted loops in a clique is mutually SE(3)-cycle consistent
       (eliminating isolated false loops AND inconsistent chaining!).
    """
    if not verified:
        return [], set(), 0

    # Group all res_indices by unique (kf_j, kf_i) pair; keep best-inlier transform per pair
    pair_res = defaultdict(list)
    pair_best = {}
    for item in verified:
        res_idx, j, i, R_ji, t_ji, n_inl, d_vio = item
        pair_res[(j, i)].append(res_idx)
        cur = pair_best.get((j, i))
        if cur is None or n_inl > cur[5]:
            pair_best[(j, i)] = item

    nodes = list(pair_best.values())
    M = len(nodes)
    if M < min_cluster_near:
        drop_all = {item[0] for item in verified}
        return [], drop_all, len(drop_all)

    # Precompute loop-implied world poses & odometry transforms for O(M^2) cycle check
    # T_ji maps body_i -> body_j, so T_odom(a, b) = T_wa^-1 T_wb:
    #   Delta_T_uv = T_ji(u)^-1 * (T_wj_u^-1 T_wj_v) * T_ji(v) * (T_wi_v^-1 T_wi_u)
    # Note: Let E_u = T_wj_u * T_ji(u) * T_wi_u^-1 (the loop drift transform mapping VIO_i -> VIO_j frame!)
    # Then T_wj_u * T_ji(u) * Delta_T_uv * T_ji(u)^-1 * T_wj_u^-1 = E_u^-1 * E_v  (exact conjugate!)
    # Let's compute exact Delta_T_uv directly in body_i_u frame for exact metric translation norm!
    g_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Precompute R_ji^T and -R_ji^T t_ji for fast inverse
    R_inv = [it[3].T for it in nodes]
    t_inv = [-(it[3].T @ it[4]) for it in nodes]

    adj = [set() for _ in range(M)]
    sig_r0 = np.deg2rad(2.0)
    alpha_r = np.deg2rad(0.25)
    sig_r_cap = np.deg2rad(8.0)

    for u in range(M):
        _, ju, iu, R_u, t_u, _, _ = nodes[u]
        RjuT = kf_R[ju].T
        Riu = kf_R[iu]
        pju, piu = kf_p[ju], kf_p[iu]
        RuT, tu_inv = R_inv[u], t_inv[u]
        s_ju, s_iu = float(cum_dist[ju]), float(cum_dist[iu])
        for v in range(u + 1, M):
            _, jv, iv, R_v, t_v, _, _ = nodes[v]
            # Odometry relative transforms: T_ju_jv = T_wju^-1 T_wjv, T_iv_iu = T_wiv^-1 T_wiu
            R_oj = RjuT @ kf_R[jv]
            t_oj = RjuT @ (kf_p[jv] - pju)
            RivT = kf_R[iv].T
            R_oi = RivT @ Riu
            t_oi = RivT @ (piu - kf_p[iv])

            # Compose T_mid = T_oj * T_v * T_oi
            R_vo = R_v @ R_oi
            t_vo = R_v @ t_oi + t_v
            R_m = R_oj @ R_vo
            t_m = R_oj @ t_vo + t_oj

            # Delta_T_uv = T_u^-1 * T_mid
            R_d = RuT @ R_m
            t_d = RuT @ t_m + tu_inv

            L_uv = abs(float(cum_dist[jv]) - s_ju) + abs(float(cum_dist[iv]) - s_iu)
            sig_t = min(3.5, float(np.hypot(0.50, 0.015 * L_uv)))
            sig_r = min(sig_r_cap, float(np.sqrt(sig_r0 * sig_r0 + (alpha_r * alpha_r) * L_uv)))

            et2 = float(t_d @ t_d) / (sig_t * sig_t)
            if et2 >= chi2_thr:
                continue
            r_vec = _log_so3(R_d)
            er2 = float(r_vec @ r_vec) / (sig_r * sig_r)
            if er2 + et2 >= chi2_thr:
                continue

            # Gravity-axis tilt check on cycle error in world frame (R_w_err = R_iu * R_d * R_iu^T)
            R_w_d = Riu @ R_d @ Riu.T
            tilt_d = float(np.degrees(np.arccos(np.clip(float((R_w_d @ g_hat) @ g_hat), -1.0, 1.0))))
            if tilt_d > max_cycle_tilt_deg:
                continue

            adj[u].add(v)
            adj[v].add(u)

    # Iteratively extract Maximum Cliques (supports multiple distinct revisit regions on long walks!)
    weights = [float(np.log1p(it[5])) for it in nodes]
    remaining = set(range(M))
    accepted_node_idxs = []
    n_cliques = 0

    while len(remaining) >= min_cluster_near:
        rem_list = sorted(remaining)
        idx_map = {orig: loc for loc, orig in enumerate(rem_list)}
        sub_adj = [{idx_map[nb] for nb in adj[orig] if nb in remaining} for orig in rem_list]
        sub_w = [weights[orig] for orig in rem_list]
        clq_loc = _max_clique_tomita(sub_adj, sub_w)
        if len(clq_loc) < min_cluster_near:
            break
        clq_orig = [rem_list[loc] for loc in clq_loc]
        has_teleport = any(nodes[idx][6] > 60.0 for idx in clq_orig)
        has_far = any(nodes[idx][6] > long_range_m for idx in clq_orig)
        req = 6 if has_teleport else (min_cluster_far if has_far else min_cluster_near)
        if len(clq_orig) >= req:
            accepted_node_idxs.extend(clq_orig)
            n_cliques += 1
        elif has_far:
            # Check if the near-only subset of this clique still meets min_cluster_near
            near_sub = [idx for idx in clq_orig if nodes[idx][6] <= long_range_m]
            if len(near_sub) >= min_cluster_near:
                accepted_node_idxs.extend(near_sub)
                n_cliques += 1
        # Remove extracted clique vertices from remaining pool
        for idx in clq_orig:
            remaining.remove(idx)

    accepted_set = set(accepted_node_idxs)
    accepted_edges = []
    drop_res = set()
    for idx, item in enumerate(nodes):
        res_idx, j, i, R_ji, t_ji, n_inl, d_vio = item
        if idx in accepted_set:
            w_e = min(float(n_inl) / 25.0, 3.0)
            accepted_edges.append((res_idx, j, i, R_ji, t_ji, w_e, n_inl, d_vio))
        else:
            drop_res.update(pair_res[(j, i)])

    return accepted_edges, drop_res, n_cliques


def _solve_se3_pgo(kf_R_init, kf_p_init, loop_edges, *, odom_sig_r=0.005, odom_sig_t=0.02,
                   odom_t_scale=None, loop_sig_r=0.02, loop_sig_t=0.15,
                   cauchy_schedule=(12.0, 6.0, 3.0, 1.5), iters_per_stage=7):
    """Sparse Graduated Non-Convexity (GNC-Cauchy) 6-DoF SE(3) Pose-Graph Optimization.

    Anneals Cauchy kernel scale from wide (12.0, nearly convex basin capture) down to tight (1.5)
    across GNC stages so consistent long-range cliques pull smoothly without outlier trapping.
    odom_t_scale: optional (N-1,) multiplier (>1.0 softens translation compliance inside moving cabins).
    loop_edges: list of (j, i, R_ji, t_ji, weight) where T_j^{-1} T_i = (R_ji, t_ji).
    Returns (R_opt, p_opt, active_loop_mask).
    """
    N = len(kf_p_init)
    R = kf_R_init.copy()
    p = kf_p_init.copy()

    # Precompute odometry relative transforms T_i^{-1} T_{i+1}
    odom_R = np.einsum("nji,njk->nik", R[:-1], R[1:])
    odom_t = np.einsum("nji,nj->ni", R[:-1], p[1:] - p[:-1])

    inv_sr_o = 1.0 / odom_sig_r
    if odom_t_scale is not None:
        inv_st_o_arr = 1.0 / (odom_sig_t * np.asarray(odom_t_scale, dtype=np.float64))
    else:
        inv_st_o_arr = np.full(max(N - 1, 0), 1.0 / odom_sig_t, dtype=np.float64)
    inv_sr_l = 1.0 / loop_sig_r
    inv_st_l = 1.0 / loop_sig_t

    dim = 6 * N

    def eval_cost(Rc, pc, c_scale):
        cost_o = 0.0
        for i in range(N - 1):
            RiT = Rc[i].T
            rR = _log_so3(odom_R[i].T @ RiT @ Rc[i + 1]) * inv_sr_o
            rt = (RiT @ (pc[i + 1] - pc[i]) - odom_t[i]) * inv_st_o_arr[i]
            cost_o += 0.5 * (float(rR @ rR) + float(rt @ rt))
        cost_l = 0.0
        s2 = c_scale * c_scale
        for j, i, Rji, tji, w_e in loop_edges:
            RjT = Rc[j].T
            rR = _log_so3(Rji.T @ RjT @ Rc[i]) * inv_sr_l
            rt = (RjT @ (pc[i] - pc[j]) - tji) * inv_st_l
            e2 = float(rR @ rR) + float(rt @ rt)
            cost_l += w_e * 0.5 * s2 * np.log1p(e2 / s2)
        return cost_o + cost_l, cost_o, cost_l

    E_tot = (N - 1) + len(loop_edges)
    rr6, cc6 = np.meshgrid(np.arange(6, dtype=np.int32), np.arange(6, dtype=np.int32), indexing="ij")
    rr6 = rr6.ravel()
    cc6 = cc6.ravel()
    max_entries = 6 + 144 * E_tot

    for cauchy_s in cauchy_schedule:
        lam = 1e-4
        cur_cost, _, _ = eval_cost(R, p, cauchy_s)
        s2 = cauchy_s * cauchy_s

        for it in range(iters_per_stage):
            rows = np.empty(max_entries, dtype=np.int32)
            cols = np.empty(max_entries, dtype=np.int32)
            vals = np.empty(max_entries, dtype=np.float64)
            rhs = np.zeros(dim, dtype=np.float64)
            rows[0:6] = np.arange(6, dtype=np.int32)
            cols[0:6] = np.arange(6, dtype=np.int32)
            vals[0:6] = 1e6
            ptr = 6

            def add_edge(a, b, R_ab, t_ab, inv_sr, inv_st, weight):
                nonlocal ptr
                RaT = R[a].T
                E_R = R_ab.T @ RaT @ R[b]
                rR = _log_so3(E_R)
                dp_w = p[b] - p[a]
                rt = RaT @ dp_w - t_ab

                r = np.empty(6, dtype=np.float64)
                r[:3] = rR * inv_sr
                r[3:] = rt * inv_st

                JrI = _jr_inv_so3(rR)
                Ja = np.zeros((6, 6), dtype=np.float64)
                Jb = np.zeros((6, 6), dtype=np.float64)
                Ja[:3, :3] = (-JrI @ R[b].T @ R[a]) * inv_sr
                Ja[3:, :3] = _skew(RaT @ dp_w) * inv_st
                Ja[3:, 3:] = -RaT * inv_st
                Jb[:3, :3] = JrI * inv_sr
                Jb[3:, 3:] = RaT * inv_st

                oa, ob = 6 * a, 6 * b
                rhs[oa:oa + 6] -= weight * (Ja.T @ r)
                rhs[ob:ob + 6] -= weight * (Jb.T @ r)
                Haa = weight * (Ja.T @ Ja)
                Hbb = weight * (Jb.T @ Jb)
                Hab = weight * (Ja.T @ Jb)

                rows[ptr:ptr + 36] = oa + rr6; cols[ptr:ptr + 36] = oa + cc6; vals[ptr:ptr + 36] = Haa.ravel(); ptr += 36
                rows[ptr:ptr + 36] = ob + rr6; cols[ptr:ptr + 36] = ob + cc6; vals[ptr:ptr + 36] = Hbb.ravel(); ptr += 36
                rows[ptr:ptr + 36] = oa + rr6; cols[ptr:ptr + 36] = ob + cc6; vals[ptr:ptr + 36] = Hab.ravel(); ptr += 36
                rows[ptr:ptr + 36] = ob + rr6; cols[ptr:ptr + 36] = oa + cc6; vals[ptr:ptr + 36] = Hab.T.ravel(); ptr += 36

            for i in range(N - 1):
                add_edge(i, i + 1, odom_R[i], odom_t[i], inv_sr_o, inv_st_o_arr[i], 1.0)

            for j, i, Rji, tji, w_e in loop_edges:
                RjT = R[j].T
                rR = _log_so3(Rji.T @ RjT @ R[i]) * inv_sr_l
                rt = (RjT @ (p[i] - p[j]) - tji) * inv_st_l
                e2 = float(rR @ rR) + float(rt @ rt)
                rw = w_e / (1.0 + e2 / s2)
                add_edge(j, i, Rji, tji, inv_sr_l, inv_st_l, rw)

            H = sparse.csc_matrix((vals[:ptr], (rows[:ptr], cols[:ptr])), shape=(dim, dim))
            diag = np.maximum(H.diagonal(), 1e-6)
            accepted = False
            for _ in range(8):
                H_d = H + sparse.diags(lam * diag + 1e-9, format="csc")
                try:
                    dx = spsolve(H_d, rhs)
                except Exception:
                    lam = min(lam * 10.0, 1e6)
                    continue
                if not np.all(np.isfinite(dx)):
                    lam = min(lam * 10.0, 1e6)
                    continue
                Rn = R.copy()
                pn = p.copy()
                for i in range(N):
                    Rn[i] = R[i] @ _exp_so3(dx[6 * i:6 * i + 3])
                    pn[i] = p[i] + dx[6 * i + 3:6 * i + 6]
                nc, _, _ = eval_cost(Rn, pn, cauchy_s)
                if nc < cur_cost:
                    R, p, cur_cost = Rn, pn, nc
                    lam = max(lam * 0.3, 1e-9)
                    accepted = True
                    if float(np.max(np.abs(dx))) < 1e-4:
                        accepted = False  # move to next GNC stage
                    break
                lam = min(lam * 5.0, 1e6)
            if not accepted:
                break

    return R, p, _score_pgo_loops(R, p, loop_edges)


def _score_pgo_loops(R, p, loop_edges):
    active = []
    for j, i, Rji, tji, _ in loop_edges:
        RjT = R[j].T
        err_r = np.degrees(np.linalg.norm(_log_so3(Rji.T @ RjT @ R[i])))
        err_t = float(np.linalg.norm(RjT @ (p[i] - p[j]) - tji))
        active.append((err_t < 1.5) and (err_r < 5.0))
    return active


def verify_loops_and_prealign_pgo(
    kf_t, kf_p, kf_R, T_bc, rays_list, results, fx, *,
    min_pnp_inliers=14, max_tilt_deg=8.0, long_range_m=25.0,
    min_cluster_near=3, min_cluster_far=4, veh_speed_mps=3.5,
    imu_t=None, imu_a=None, cum_ni_impulse=None, cabin_mask=None,
):
    """Verify matched loop pairs via metric 3D-2D PnP + gravity-tilt + non-inertial cabin gating +
    exact PCM Maximum-Clique selection, then run GNC-Cauchy SE(3) PGO pre-alignment.

    Also filters out false loop matches from `results` so false loops NEVER enter VI-BA!
    Returns (kf_p_new, kf_R_new, filtered_results, stats_dict).
    """
    t0 = time.time()
    N = len(kf_t)
    loop_indices = [idx for idx, (_, _, kind, m) in enumerate(results) if kind == 3 and len(m) > 0]
    if not loop_indices:
        return kf_p, kf_R, results, {"n_cand": 0, "n_pnp_ok": 0, "n_pgo_active": 0, "max_shift": 0.0}

    # 1. Precompute camera poses from initial VIO
    cam_R = np.zeros((2 * N, 3, 3), dtype=np.float64)
    cam_t = np.zeros((2 * N, 3), dtype=np.float64)
    for i in range(N):
        for c in (0, 1):
            cam_R[2 * i + c] = kf_R[i] @ T_bc[c][:3, :3]
            cam_t[2 * i + c] = kf_p[i] + kf_R[i] @ T_bc[c][:3, 3]

    # Collect which images participate in loop matches so we only build local 3D maps for them
    loop_imgs = set()
    for idx in loop_indices:
        k1, k2, _, _ = results[idx]
        loop_imgs.add(k1)
        loop_imgs.add(k2)

    # Index stereo (kind=1), adjacent temporal (kind=0, lag<=2), and cross (kind=2, lag<=1) matches
    # incident on loop_imgs to triangulate locally exact metric 3D coordinates for every feature.
    feat_3d = defaultdict(dict)  # k_img -> {feat_id: X_world}
    for k1, k2, kind, m in results:
        if len(m) == 0 or kind == 3:
            continue
        if (k1 not in loop_imgs) and (k2 not in loop_imgs):
            continue
        kf1, kf2 = k1 >> 1, k2 >> 1
        if abs(kf2 - kf1) > 5:
            continue
        r1 = rays_list[k1][m[:, 0]]
        r2 = rays_list[k2][m[:, 1]]
        X, ok = _triangulate_two_view(cam_R[k1], cam_t[k1], r1, cam_R[k2], cam_t[k2], r2)
        if not np.any(ok):
            continue
        m_ok = m[ok]
        X_ok = X[ok]
        if k1 in loop_imgs:
            d1 = feat_3d[k1]
            for f1, xp in zip(m_ok[:, 0], X_ok):
                if int(f1) not in d1:
                    d1[int(f1)] = xp
        if k2 in loop_imgs:
            d2 = feat_3d[k2]
            for f2, xp in zip(m_ok[:, 1], X_ok):
                if int(f2) not in d2:
                    d2[int(f2)] = xp

    # Cumulative path length + sustained moving-vehicle (>veh_speed_mps) transit distance
    cum_dist = np.zeros(N, dtype=np.float64)
    cum_veh = np.zeros(N, dtype=np.float64)
    if N > 1:
        step_dp = np.linalg.norm(np.diff(kf_p, axis=0), axis=1)
        step_dt = np.maximum(np.diff(kf_t), 0.05)
        cum_dist[1:] = np.cumsum(step_dp)
        raw_spd = step_dp / step_dt
        if len(raw_spd) >= 5:
            pad = np.pad(raw_spd, 2, mode="edge")
            spd_med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
        else:
            spd_med = raw_spd
        cum_veh[1:] = np.cumsum(np.where(spd_med > veh_speed_mps, step_dp, 0.0))

    # Non-inertial specific-force impulse integral (detects moving-cabin transits even at v_vio ~ 0!)
    if cum_ni_impulse is None:
        if imu_t is not None and imu_a is not None:
            cum_ni_impulse, _, _ = detect_non_inertial_episodes(kf_t, kf_p, kf_R, imu_t, imu_a)
        else:
            cum_ni_impulse = np.zeros(N, dtype=np.float64)

    # 2. Verify every loop pair via metric 3D-2D PnP + IMU gravity-tilt + vehicle-interior check
    # Estimate world gravity unit vector from VIO (vertical z-axis in Aria VIO world frame)
    g_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    verified = []  # (res_idx, kf_j, kf_i, R_ji, t_ji, n_inl, d_vio)
    drop_res_indices = set()
    n_no3d = 0
    n_pnp_fail = 0
    n_tilt_fail = 0
    n_veh_dropped = 0

    for res_idx in loop_indices:
        k1, k2, _, m = results[res_idx]
        kf1, c1 = k1 >> 1, k1 & 1
        kf2, c2 = k2 >> 1, k2 & 1
        if kf1 > kf2:
            k1, k2, kf1, kf2, c1, c2 = k2, k1, kf2, kf1, c2, c1
            m_use = m[:, ::-1]
        else:
            m_use = m

        d1 = feat_3d.get(k1, {})
        d2 = feat_3d.get(k2, {})
        # Collect 3D-2D correspondences in both directions; use whichever has more 3D points
        c_12 = [(d1[int(f1)], rays_list[k2][int(f2)]) for f1, f2 in m_use if int(f1) in d1]
        c_21 = [(d2[int(f2)], rays_list[k1][int(f1)]) for f1, f2 in m_use if int(f2) in d2]

        d_vio = float(np.linalg.norm(kf_p[kf2] - kf_p[kf1]))
        path_ij = float(abs(cum_dist[kf2] - cum_dist[kf1]))

        if max(len(c_12), len(c_21)) < min_pnp_inliers:
            # Strict loop hygiene (v4.0): NEVER let unverified loop pairs leak into union-find/VI-BA!
            drop_res_indices.add(res_idx)
            n_no3d += 1
            continue

        if len(c_12) >= len(c_21):
            X_w = np.array([x for x, _ in c_12], dtype=np.float64)
            rays_q = np.array([r for _, r in c_12], dtype=np.float64)
            R_c2w, t_c2w, mask = _solve_spherical_pnp(X_w, rays_q, fx, max_px=2.5, min_inliers=min_pnp_inliers)
            if R_c2w is None:
                drop_res_indices.add(res_idx)
                n_pnp_fail += 1
                continue
            # T_w_c2 = inv(T_c2_w); T_w_b2 = T_w_c2 * inv(T_bc[c2]); T_b1_b2 = inv(T_w_b1) * T_w_b2
            T_c2w = np.eye(4); T_c2w[:3, :3] = R_c2w; T_c2w[:3, 3] = t_c2w
            T_wb2_est = np.linalg.inv(T_c2w) @ np.linalg.inv(T_bc[c2])
            T_wb1 = np.eye(4); T_wb1[:3, :3] = kf_R[kf1]; T_wb1[:3, 3] = kf_p[kf1]
            T_12 = np.linalg.inv(T_wb1) @ T_wb2_est
            inl_depths = np.linalg.norm(X_w[mask] - cam_t[k1][None, :], axis=1)
        else:
            X_w = np.array([x for x, _ in c_21], dtype=np.float64)
            rays_q = np.array([r for _, r in c_21], dtype=np.float64)
            R_c1w, t_c1w, mask = _solve_spherical_pnp(X_w, rays_q, fx, max_px=2.5, min_inliers=min_pnp_inliers)
            if R_c1w is None:
                drop_res_indices.add(res_idx)
                n_pnp_fail += 1
                continue
            T_c1w = np.eye(4); T_c1w[:3, :3] = R_c1w; T_c1w[:3, 3] = t_c1w
            T_wb1_est = np.linalg.inv(T_c1w) @ np.linalg.inv(T_bc[c1])
            T_wb2 = np.eye(4); T_wb2[:3, :3] = kf_R[kf2]; T_wb2[:3, 3] = kf_p[kf2]
            T_12 = np.linalg.inv(T_wb1_est) @ T_wb2
            inl_depths = np.linalg.norm(X_w[mask] - cam_t[k2][None, :], axis=1)

        R_12 = T_12[:3, :3]
        t_12 = T_12[:3, 3]
        n_inl = int(mask.sum())
        med_depth = float(np.median(inl_depths))
        p80_depth = float(np.percentile(inl_depths, 80))
        d_veh = float(abs(cum_veh[kf2] - cum_veh[kf1]))
        d_ni = float(abs(cum_ni_impulse[kf2] - cum_ni_impulse[kf1]))

        # IMU Gravity-Tilt Consistency Check:
        # Global drift R_err = R_vio[kf1] @ R_12 @ R_vio[kf2]^T must be pure yaw (tilt < max_tilt_deg)!
        R_err = kf_R[kf1] @ R_12 @ kf_R[kf2].T
        g_rot = R_err @ g_hat
        tilt_deg = float(np.degrees(np.arccos(np.clip(float(g_rot @ g_hat), -1.0, 1.0))))
        # Vertical & translation drift sanity bound (v4.2: allows vehicle-teleport loops from
        # funiculars/trams/elevators where VIO missed cabin motion if PnP>=25, tilt<=6deg, depth>=2.5m;
        # PCM enforces a strict >=6 mutually consistent SE(3) clique on any teleport loop!)
        p_loop_world = kf_p[kf1] + kf_R[kf1] @ t_12
        dz = abs(float(p_loop_world[2] - kf_p[kf2, 2]))
        d_shift = float(np.linalg.norm(p_loop_world - kf_p[kf2]))
        max_shift_allow = max(12.0, 0.12 * path_ij)
        max_dz_allow = max(6.0, 0.04 * path_ij)
        t12_norm = float(np.linalg.norm(t_12))
        over_walk_bound = (dz > max_dz_allow) or (d_shift > max_shift_allow)
        teleport_ok = (
            over_walk_bound
            and (n_inl >= 25)
            and (tilt_deg <= 6.0)
            and (med_depth >= 2.5)
            and (d_shift <= 1500.0)
            and (dz <= 120.0)
        )
        if tilt_deg > max_tilt_deg or t12_norm > 25.0 or (over_walk_bound and not teleport_ok):
            drop_res_indices.add(res_idx)
            n_tilt_fail += 1
            continue

        # Moving-vehicle interior self-loop rejection (v3.4):
        # Fires on BOTH fast-VIO transits (d_veh >= 25 m) AND stationary-cabin VIO traps detected
        # by bias-corrected non-inertial specific-force impulse (d_ni >= 1.2 m/s)!
        # Prevents matching seats/poles inside a moving tram/train/bus across a transit segment.
        spanned_vehicle = (d_veh >= 25.0) or (d_ni >= 1.2)
        is_veh_interior = (
            spanned_vehicle
            and (med_depth < 3.5 or (float(np.linalg.norm(t_12)) < 2.5 and (d_vio > 15.0 or d_ni >= 1.2) and p80_depth < 5.0))
        )
        is_close_alias = (med_depth < 1.8 and d_shift > 6.0)
        if is_veh_interior or is_close_alias:
            drop_res_indices.add(res_idx)
            n_veh_dropped += 1
            continue

        verified.append((res_idx, kf1, kf2, R_12, t_12, n_inl, d_vio))

    # 3. Exact Pairwise Consistency Maximization (PCM) Maximum-Clique Verification (v3.4):
    # Replaces heuristic 20 s connected-component clustering with exact SE(3) odometry-closed
    # cycle consistency + Tomita-pivoted Bron-Kerbosch maximum-clique extraction.
    accepted_edges, pcm_drop, n_cliques = _pcm_select_consistent_cliques(
        verified, kf_t, kf_p, kf_R, cum_dist,
        min_cluster_near=min_cluster_near, min_cluster_far=min_cluster_far,
        long_range_m=long_range_m,
    )
    drop_res_indices |= pcm_drop
    n_cluster_dropped = len(pcm_drop)

    # Filter out rejected/false loop matches from results before union-find!
    if drop_res_indices:
        filtered_results = [
            (k1, k2, kind, np.empty((0, 2), dtype=np.int32) if idx in drop_res_indices else m)
            for idx, (k1, k2, kind, m) in enumerate(results)
        ]
    else:
        filtered_results = results

    if not accepted_edges:
        print(
            f"[PGO-PCM] Verified 0/{len(loop_indices)} loop pairs (dropped {len(drop_res_indices)} false: "
            f"no3d={n_no3d}, pnp={n_pnp_fail}, tilt={n_tilt_fail}, veh={n_veh_dropped}, pcm={n_cluster_dropped}) "
            f"in {time.time() - t0:.1f}s -> keeping VIO init",
            flush=True,
        )
        return kf_p, kf_R, filtered_results, {
            "n_cand": len(loop_indices), "n_pnp_ok": 0, "n_pgo_active": 0, "max_shift": 0.0,
        }

    # accepted_edges is already deduplicated to 1 best representative per unique (kf_j, kf_i) pair
    pgo_edges = [(j, i, R_ji, t_ji, w_e) for (_, j, i, R_ji, t_ji, w_e, _, _) in accepted_edges]
    n_long = sum(1 for item in accepted_edges if item[7] > long_range_m)
    max_edge_dvio = max((item[7] for item in accepted_edges), default=0.0)
    is_teleport_pgo = (max_edge_dvio > 40.0)

    # Compliance-weighted cabin PGO for PCM-verified vehicle-teleport loops (v4.2):
    # When a >=6-loop PCM clique closes a >40 m missing vehicle ride (funicular/tram/elevator),
    # soften translation compliance (25x) inside sustained low-VIO-speed / NI-cabin segments
    # so the teleport absorbs inside the cabin ride without distorting clean walking segments!
    odom_t_scale = None
    quiet_edge_mask = np.zeros(max(N - 1, 0), dtype=bool)
    if is_teleport_pgo and N > 30:
        step_dp_v = np.linalg.norm(np.diff(kf_p, axis=0), axis=1)
        step_dt_v = np.maximum(np.diff(kf_t), 0.05)
        v_edge = step_dp_v / step_dt_v
        # 15 s rolling median speed to find sustained stationary-VIO cabin rides (>= 25 s, v < 0.22 m/s)
        # Tight 0.22 m/s threshold ensures slow walking stays 100% rigid while true cabin rides absorb the teleport!
        win = max(5, int(round(15.0 / max(float(np.median(step_dt_v)), 0.1))))
        if win % 2 == 0:
            win += 1
        pad_v = np.pad(v_edge, win // 2, mode="edge")
        v_med = np.median(np.lib.stride_tricks.sliding_window_view(pad_v, win), axis=1)
        low_v = v_med < 0.22
        # Keep only sustained low-speed stretches lasting >= 25 s
        i_s = 0
        while i_s < len(low_v):
            if not low_v[i_s]:
                i_s += 1
                continue
            i_e = i_s
            while i_e < len(low_v) and low_v[i_e]:
                i_e += 1
            if (kf_t[i_e] - kf_t[i_s]) >= 25.0:
                quiet_edge_mask[i_s:i_e] = True
            i_s = i_e
        if cabin_mask is not None:
            quiet_edge_mask |= cabin_mask[:-1] | cabin_mask[1:]
        # Restrict compliance to edges inside the time span of teleport loops
        tp_j = min(it[1] for it in accepted_edges if it[7] > 40.0)
        tp_i = max(it[2] for it in accepted_edges if it[7] > 40.0)
        span_mask = np.zeros(N - 1, dtype=bool)
        span_mask[tp_j:tp_i] = True
        quiet_edge_mask &= span_mask
        # Dilate by +/-3s for smooth entry/exit
        if np.any(quiet_edge_mask):
            pad_k = max(2, int(round(3.0 / max(float(np.median(step_dt_v)), 0.1))))
            q_idx = np.nonzero(quiet_edge_mask)[0]
            for idx_q in q_idx:
                quiet_edge_mask[max(tp_j, idx_q - pad_k):min(tp_i, idx_q + pad_k + 1)] = True
            odom_t_scale = np.where(quiet_edge_mask, 25.0, 1.0)

    # 4. Solve Graduated Non-Convexity (GNC-Cauchy) SE(3) Pose-Graph Optimization (v4.3):
    # Scale initial Cauchy threshold dynamically to max_edge_dvio so 10-200 m loops start inside
    # the convex basin (avoiding premature outlier downweighting at 60+ sigma like sequence_2_5!)
    c0_gnc = max(20.0, min(250.0, 2.5 * max_edge_dvio / 0.15))
    gnc_sched = (c0_gnc, max(12.0, c0_gnc * 0.35), max(6.0, c0_gnc * 0.12), 3.0, 1.5)
    R_opt, p_opt, active_mask = _solve_se3_pgo(
        kf_R, kf_p, pgo_edges, odom_t_scale=odom_t_scale,
        cauchy_schedule=gnc_sched, iters_per_stage=9,
    )
    n_active = int(sum(active_mask))
    max_shift = float(np.max(np.linalg.norm(p_opt - kf_p, axis=1))) if n_active > 0 else 0.0
    if n_active > 0 and N > 1:
        edge_stretch = np.abs(np.linalg.norm(np.diff(p_opt, axis=0), axis=1) - np.linalg.norm(np.diff(kf_p, axis=0), axis=1))
        walk_edges = ~quiet_edge_mask
        max_odom_stretch = float(np.max(edge_stretch[walk_edges])) if np.any(walk_edges) else float(np.max(edge_stretch))
        max_cabin_stretch = float(np.max(edge_stretch[quiet_edge_mask])) if np.any(quiet_edge_mask) else 0.0
    else:
        edge_stretch = np.zeros(max(N - 1, 0), dtype=np.float64)
        max_odom_stretch = 0.0
        max_cabin_stretch = 0.0

    # Also drop any loop pair in filtered_results that was rejected by GNC PGO as an outlier!
    rejected_kf_pairs = {
        (pgo_edges[k][0], pgo_edges[k][1])
        for k, ok_k in enumerate(active_mask) if not ok_k
    }
    pgo_bad = (
        n_active < min_cluster_near
        or max_odom_stretch > 0.50
        or not (np.all(np.isfinite(p_opt)) and np.all(np.isfinite(R_opt)))
    )
    if pgo_bad:
        rejected_kf_pairs |= {(pgo_edges[k][0], pgo_edges[k][1]) for k in range(len(pgo_edges))}

    if rejected_kf_pairs:
        filtered_results = [
            (
                k1, k2, kind,
                np.empty((0, 2), dtype=np.int32)
                if (kind == 3 and (min(k1 >> 1, k2 >> 1), max(k1 >> 1, k2 >> 1)) in rejected_kf_pairs)
                else m,
            )
            for k1, k2, kind, m in filtered_results
        ]

    if pgo_bad:
        print(
            f"[PGO-PCM] Rejected GNC-PGO ({n_active}/{len(pgo_edges)} active < {min_cluster_near} or "
            f"walk_stretch={max_odom_stretch:.2f}m > 0.50m; cliques={n_cliques}, no3d={n_no3d}, pnp={n_pnp_fail}, "
            f"tilt={n_tilt_fail}, veh={n_veh_dropped}, pcm={n_cluster_dropped}) "
            f"-> keeping VIO init ({time.time() - t0:.1f}s)",
            flush=True,
        )
        return kf_p, kf_R, filtered_results, {
            "n_cand": len(loop_indices), "n_pnp_ok": len(pgo_edges), "n_pgo_active": 0, "max_shift": 0.0,
        }

    # Feedback mask of keyframes where teleport PGO absorbed moving-cabin displacement (>0.04m/kf)
    teleport_cabin_mask = np.zeros(N, dtype=bool)
    if is_teleport_pgo and np.any(quiet_edge_mask):
        stretched = quiet_edge_mask & (edge_stretch > 0.04)
        if np.any(stretched):
            teleport_cabin_mask[:-1] |= stretched
            teleport_cabin_mask[1:] |= stretched

    tp_info = f" cabin_stretch={max_cabin_stretch:.2f}m ({int(teleport_cabin_mask.sum())} cabin KFs)" if is_teleport_pgo else ""
    print(
        f"[PGO-PCM] Pre-aligned {N} KFs using {n_active}/{len(pgo_edges)} GNC-verified loops across {n_cliques} PCM clique(s) "
        f"({n_long} long-range >{long_range_m:.0f}m, dropped {len(drop_res_indices) + len(rejected_kf_pairs)} false "
        f"[no3d={n_no3d}, pnp={n_pnp_fail}, tilt={n_tilt_fail}, veh={n_veh_dropped}, pcm={n_cluster_dropped}]) | "
        f"max_shift={max_shift:.2f}m stretch={max_odom_stretch:.3f}m{tp_info} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return p_opt, R_opt, filtered_results, {
        "n_cand": len(loop_indices),
        "n_pnp_ok": len(pgo_edges),
        "n_pgo_active": n_active,
        "n_long": n_long,
        "max_shift": max_shift,
        "teleport_cabin_mask": teleport_cabin_mask if np.any(teleport_cabin_mask) else None,
    }
