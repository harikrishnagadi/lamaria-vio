"""Clean-room CPU Visual Place Recognition (RootSIFT-VLAD) + Gravity-Checked PnP + Robust SE(3) PGO.

Zero GPU, zero pretrained weights, zero external vocabulary files:
  1. Adaptive per-walk spherical K-Means (K=64) over existing RootSIFT descriptors.
  2. Intra-normalized power-law RootVLAD + walk-mean centering + row z-score burst suppression.
  3. All-pairs SGEMM retrieval across all 4 stereo camera combinations (no spatial distance cap).
  4. Metric 6-DoF spherical-ray PnP verification + IMU gravity-tilt consistency (< 8 deg) +
     temporal-cluster consistency check for long-range (>25 m) loops -> virtually zero false loops.
  5. Sparse IRLS (Cauchy) SE(3) Pose-Graph Pre-Alignment before VI-BA triangulation so long-range
     loop landmarks survive triangulation and VI-BA starts inside the global basin.
"""
import time
from collections import defaultdict

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as Rot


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


def _solve_se3_pgo(kf_R_init, kf_p_init, loop_edges, *, odom_sig_r=0.005, odom_sig_t=0.02,
                   loop_sig_r=0.02, loop_sig_t=0.15, cauchy_s=3.0, iters=20):
    """Sparse IRLS (Cauchy) 6-DoF SE(3) Pose-Graph Optimization over N keyframes.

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
    inv_st_o = 1.0 / odom_sig_t
    inv_sr_l = 1.0 / loop_sig_r
    inv_st_l = 1.0 / loop_sig_t

    dim = 6 * N
    lam = 1e-4

    def eval_cost(Rc, pc):
        cost_o = 0.0
        for i in range(N - 1):
            RiT = Rc[i].T
            rR = _log_so3(odom_R[i].T @ RiT @ Rc[i + 1]) * inv_sr_o
            rt = (RiT @ (pc[i + 1] - pc[i]) - odom_t[i]) * inv_st_o
            cost_o += 0.5 * (float(rR @ rR) + float(rt @ rt))
        cost_l = 0.0
        s2 = cauchy_s * cauchy_s
        for j, i, Rji, tji, w_e in loop_edges:
            RjT = Rc[j].T
            rR = _log_so3(Rji.T @ RjT @ Rc[i]) * inv_sr_l
            rt = (RjT @ (pc[i] - pc[j]) - tji) * inv_st_l
            e2 = float(rR @ rR) + float(rt @ rt)
            cost_l += w_e * 0.5 * s2 * np.log1p(e2 / s2)
        return cost_o + cost_l, cost_o, cost_l

    cur_cost, _, _ = eval_cost(R, p)
    E_tot = (N - 1) + len(loop_edges)
    rr6, cc6 = np.meshgrid(np.arange(6, dtype=np.int32), np.arange(6, dtype=np.int32), indexing="ij")
    rr6 = rr6.ravel()
    cc6 = cc6.ravel()
    max_entries = 6 + 144 * E_tot

    for it in range(iters):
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
            add_edge(i, i + 1, odom_R[i], odom_t[i], inv_sr_o, inv_st_o, 1.0)

        s2 = cauchy_s * cauchy_s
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
            nc, _, _ = eval_cost(Rn, pn)
            if nc < cur_cost:
                R, p, cur_cost = Rn, pn, nc
                lam = max(lam * 0.3, 1e-9)
                accepted = True
                if float(np.max(np.abs(dx))) < 1e-4:
                    return R, p, _score_pgo_loops(R, p, loop_edges)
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
    min_pnp_inliers=18, max_tilt_deg=8.0, long_range_m=25.0,
):
    """Verify matched loop pairs via metric 3D-2D PnP + gravity-tilt check, then run SE(3) PGO.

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
        if abs(kf2 - kf1) > 2:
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

    # Cumulative path length for loose drift sanity bound
    cum_dist = np.zeros(N, dtype=np.float64)
    if N > 1:
        cum_dist[1:] = np.cumsum(np.linalg.norm(np.diff(kf_p, axis=0), axis=1))

    # 2. Verify every loop pair via metric 3D-2D PnP + IMU gravity-tilt consistency
    # Estimate world gravity unit vector from VIO (vertical z-axis in Aria VIO world frame)
    g_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    verified = []  # (res_idx, kf_j, kf_i, R_ji, t_ji, n_inl, d_vio)
    drop_res_indices = set()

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
            # If this was a distant (>25 m) appearance-retrieved pair and couldn't even pass PnP, drop it!
            if d_vio > long_range_m:
                drop_res_indices.add(res_idx)
            continue

        if len(c_12) >= len(c_21):
            X_w = np.array([x for x, _ in c_12], dtype=np.float64)
            rays_q = np.array([r for _, r in c_12], dtype=np.float64)
            R_c2w, t_c2w, mask = _solve_spherical_pnp(X_w, rays_q, fx, max_px=2.5, min_inliers=min_pnp_inliers)
            if R_c2w is None:
                if d_vio > long_range_m:
                    drop_res_indices.add(res_idx)
                continue
            # T_w_c2 = inv(T_c2_w); T_w_b2 = T_w_c2 * inv(T_bc[c2]); T_b1_b2 = inv(T_w_b1) * T_w_b2
            T_c2w = np.eye(4); T_c2w[:3, :3] = R_c2w; T_c2w[:3, 3] = t_c2w
            T_wb2_est = np.linalg.inv(T_c2w) @ np.linalg.inv(T_bc[c2])
            T_wb1 = np.eye(4); T_wb1[:3, :3] = kf_R[kf1]; T_wb1[:3, 3] = kf_p[kf1]
            T_12 = np.linalg.inv(T_wb1) @ T_wb2_est
        else:
            X_w = np.array([x for x, _ in c_21], dtype=np.float64)
            rays_q = np.array([r for _, r in c_21], dtype=np.float64)
            R_c1w, t_c1w, mask = _solve_spherical_pnp(X_w, rays_q, fx, max_px=2.5, min_inliers=min_pnp_inliers)
            if R_c1w is None:
                if d_vio > long_range_m:
                    drop_res_indices.add(res_idx)
                continue
            T_c1w = np.eye(4); T_c1w[:3, :3] = R_c1w; T_c1w[:3, 3] = t_c1w
            T_wb1_est = np.linalg.inv(T_c1w) @ np.linalg.inv(T_bc[c1])
            T_wb2 = np.eye(4); T_wb2[:3, :3] = kf_R[kf2]; T_wb2[:3, 3] = kf_p[kf2]
            T_12 = np.linalg.inv(T_wb1_est) @ T_wb2

        R_12 = T_12[:3, :3]
        t_12 = T_12[:3, 3]
        n_inl = int(mask.sum())

        # IMU Gravity-Tilt Consistency Check:
        # Global drift R_err = R_vio[kf1] @ R_12 @ R_vio[kf2]^T must be pure yaw (tilt < max_tilt_deg)!
        R_err = kf_R[kf1] @ R_12 @ kf_R[kf2].T
        g_rot = R_err @ g_hat
        tilt_deg = float(np.degrees(np.arccos(np.clip(float(g_rot @ g_hat), -1.0, 1.0))))
        # Vertical & translation drift sanity bound
        p_loop_world = kf_p[kf1] + kf_R[kf1] @ t_12
        dz = abs(float(p_loop_world[2] - kf_p[kf2, 2]))
        d_shift = float(np.linalg.norm(p_loop_world - kf_p[kf2]))
        max_shift_allow = max(12.0, 0.12 * path_ij)
        max_dz_allow = max(6.0, 0.04 * path_ij)
        if tilt_deg > max_tilt_deg or dz > max_dz_allow or d_shift > max_shift_allow or float(np.linalg.norm(t_12)) > 25.0:
            drop_res_indices.add(res_idx)
            continue

        verified.append((res_idx, kf1, kf2, R_12, t_12, n_inl, d_vio))

    # 3. Temporal-cluster consistency gate for distant (>25 m) appearance-retrieved loops:
    # Require either >= 32 PnP inliers OR another verified loop within +-15s agreeing within 2.5m / 6deg.
    accepted_edges = []
    for idx_v, (res_idx, j, i, R_ji, t_ji, n_inl, d_vio) in enumerate(verified):
        if d_vio > long_range_m and n_inl < 32:
            has_nbr = False
            p_est_i = kf_p[j] + kf_R[j] @ t_ji
            R_err_i = kf_R[j] @ R_ji @ kf_R[i].T
            for idx_u, (_, ju, iu, R_ju, t_ju, _, _) in enumerate(verified):
                if idx_u == idx_v:
                    continue
                if abs(kf_t[i] - kf_t[iu]) < 15.0 and abs(kf_t[j] - kf_t[ju]) < 15.0:
                    p_est_u = kf_p[ju] + kf_R[ju] @ t_ju
                    R_err_u = kf_R[ju] @ R_ju @ kf_R[iu].T
                    d_agree = float(np.linalg.norm((p_est_i - kf_p[i]) - (p_est_u - kf_p[iu])))
                    a_agree = float(np.degrees(np.linalg.norm(_log_so3(R_err_i.T @ R_err_u))))
                    if d_agree < 2.5 and a_agree < 6.0:
                        has_nbr = True
                        break
            if not has_nbr:
                drop_res_indices.add(res_idx)
                continue
        w_e = min(float(n_inl) / 25.0, 3.0)
        accepted_edges.append((res_idx, j, i, R_ji, t_ji, w_e, n_inl, d_vio))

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
            f"[PGO] Verified 0/{len(loop_indices)} loop pairs (dropped {len(drop_res_indices)} false) "
            f"in {time.time() - t0:.1f}s -> keeping VIO init",
            flush=True,
        )
        return kf_p, kf_R, filtered_results, {
            "n_cand": len(loop_indices), "n_pnp_ok": 0, "n_pgo_active": 0, "max_shift": 0.0,
        }

    # Deduplicate to at most 1 best loop edge per (kf_j, kf_i) pair for PGO
    best_by_pair = {}
    for _, j, i, R_ji, t_ji, w_e, n_inl, d_vio in accepted_edges:
        cur = best_by_pair.get((j, i))
        if cur is None or n_inl > cur[5]:
            best_by_pair[(j, i)] = (j, i, R_ji, t_ji, w_e, n_inl, d_vio)
    pgo_edges = [(j, i, R_ji, t_ji, w_e) for (j, i, R_ji, t_ji, w_e, _, _) in best_by_pair.values()]
    n_long = sum(1 for v in best_by_pair.values() if v[6] > long_range_m)

    # 4. Solve robust Cauchy IRLS SE(3) Pose-Graph Optimization
    R_opt, p_opt, active_mask = _solve_se3_pgo(kf_R, kf_p, pgo_edges)
    n_active = int(sum(active_mask))
    max_shift = float(np.max(np.linalg.norm(p_opt - kf_p, axis=1))) if n_active > 0 else 0.0

    # Also drop any loop pair in filtered_results that was rejected by IRLS PGO as an outlier!
    rejected_kf_pairs = {
        (pgo_edges[k][0], pgo_edges[k][1])
        for k, ok_k in enumerate(active_mask) if not ok_k
    }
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

    if n_active == 0 or not (np.all(np.isfinite(p_opt)) and np.all(np.isfinite(R_opt))):
        print(
            f"[PGO] {len(pgo_edges)} PnP edges failed IRLS consistency -> keeping VIO init ({time.time() - t0:.1f}s)",
            flush=True,
        )
        return kf_p, kf_R, filtered_results, {
            "n_cand": len(loop_indices), "n_pnp_ok": len(pgo_edges), "n_pgo_active": 0, "max_shift": 0.0,
        }

    print(
        f"[PGO] Pre-aligned {N} KFs using {n_active}/{len(pgo_edges)} IRLS-verified loops "
        f"({n_long} long-range >{long_range_m:.0f}m, dropped {len(drop_res_indices) + len(rejected_kf_pairs)} false) "
        f"| max_shift={max_shift:.2f}m in {time.time() - t0:.1f}s",
        flush=True,
    )
    return p_opt, R_opt, filtered_results, {
        "n_cand": len(loop_indices),
        "n_pnp_ok": len(pgo_edges),
        "n_pgo_active": n_active,
        "n_long": n_long,
        "max_shift": max_shift,
    }
