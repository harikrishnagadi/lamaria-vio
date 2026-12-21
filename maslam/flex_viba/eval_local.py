"""Fast, Docker-free local evaluator for LaMAria Control-Point (CP) Score and Sim3 ATE.

Reproduces `lamaria-eval` (`evaluate_wrt_control_points` + `evaluate_wrt_mps`) using
pure NumPy/SciPy:
  - COLMAP RAD_TAN_THIN_PRISM_FISHEYE projection & Newton unprojection
  - RANSAC DLT triangulation of each control point (4 px reprojection threshold)
  - Robust Sim(3) alignment + nonlinear least-squares refinement of (Sim3, CP xyz)
  - Exact piecewise-linear LaMAria CP Score and CP Recall@1m
  - Sim(3) / SE(3) ATE RMSE against pseudo-GT (`pgt.txt`)
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot, Slerp

ORIGIN = np.array([2683000.0, 1248000.0, 400.0], dtype=np.float64)


def project_rttp(pts_cam, params):
    """Project (N, 3) points in camera frame using COLMAP RAD_TAN_THIN_PRISM_FISHEYE."""
    fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    k0, k1, k2, k3, k4, k5 = params[4:10]
    p0, p1 = params[10], params[11]
    s0, s1, s2, s3 = params[12:16]

    x, y, z = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
    r_xy = np.hypot(x, y)
    theta = np.arctan2(r_xy, z)
    scale = np.where(r_xy > 1e-12, theta / np.maximum(r_xy, 1e-12), 1.0 / np.maximum(z, 1e-12))
    u = x * scale
    v = y * scale

    th2 = theta * theta
    th4 = th2 * th2
    th6 = th4 * th2
    th8 = th4 * th4
    th10 = th8 * th2
    th12 = th6 * th6
    radial = 1.0 + k0 * th2 + k1 * th4 + k2 * th6 + k3 * th8 + k4 * th10 + k5 * th12

    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    r4 = r2 * r2
    du = u * radial + (p0 * (r2 + 2.0 * u2) + 2.0 * p1 * uv) + (s0 * r2 + s1 * r4)
    dv = v * radial + (2.0 * p0 * uv + p1 * (r2 + 2.0 * v2)) + (s2 * r2 + s3 * r4)
    return np.column_stack([fx * du + cx, fy * dv + cy])


def unproject_rttp(uv_px, params, iters=12):
    """Unproject (N, 2) pixel coordinates to unit 3D rays via damped Newton iteration."""
    fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    k0, k1, k2, k3, k4, k5 = params[4:10]
    p0, p1 = params[10], params[11]
    s0, s1, s2, s3 = params[12:16]

    du_t = (uv_px[:, 0] - cx) / fx
    dv_t = (uv_px[:, 1] - cy) / fy
    u = du_t.copy()
    v = dv_t.copy()
    eps = 1e-6

    def distort(uu, vv):
        r2 = uu * uu + vv * vv
        r4 = r2 * r2
        r6 = r4 * r2
        r8 = r4 * r4
        r10 = r8 * r2
        r12 = r6 * r6
        rad = 1.0 + k0 * r2 + k1 * r4 + k2 * r6 + k3 * r8 + k4 * r10 + k5 * r12
        uv_ = uu * vv
        f0 = uu * rad + p0 * (r2 + 2.0 * uu * uu) + 2.0 * p1 * uv_ + s0 * r2 + s1 * r4
        f1 = vv * rad + 2.0 * p0 * uv_ + p1 * (r2 + 2.0 * vv * vv) + s2 * r2 + s3 * r4
        return f0, f1

    for _ in range(iters):
        f0, f1 = distort(u, v)
        r0, r1 = f0 - du_t, f1 - dv_t
        if np.max(np.abs(r0)) < 1e-10 and np.max(np.abs(r1)) < 1e-10:
            break
        f0_u, f1_u = distort(u + eps, v)
        f0_v, f1_v = distort(u, v + eps)
        j00 = (f0_u - f0) / eps
        j10 = (f1_u - f1) / eps
        j01 = (f0_v - f0) / eps
        j11 = (f1_v - f1) / eps
        det = j00 * j11 - j01 * j10
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        u -= (j11 * r0 - j01 * r1) / det
        v -= (-j10 * r0 + j00 * r1) / det

    theta = np.hypot(u, v)
    sinc = np.where(theta > 1e-12, np.sin(theta) / np.maximum(theta, 1e-12), 1.0)
    return np.column_stack([u * sinc, v * sinc, np.cos(theta)])


def project_radtan(pts_cam, params):
    """Project (N, 3) points in camera frame using OpenCV/Kalibr PINHOLE_RADTAN (k1, k2, p1, p2)."""
    fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    k1, k2, p1, p2 = params[4], params[5], params[6], params[7]
    z = np.maximum(pts_cam[:, 2], 1e-9)
    u = pts_cam[:, 0] / z
    v = pts_cam[:, 1] / z
    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    r4 = r2 * r2
    rad = 1.0 + k1 * r2 + k2 * r4
    du = u * rad + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2)
    dv = v * rad + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * uv
    return np.column_stack([fx * du + cx, fy * dv + cy])


def unproject_radtan(uv_px, params, iters=15):
    """Unproject (N, 2) pixel coordinates to unit 3D rays for PINHOLE_RADTAN (k1, k2, p1, p2)."""
    fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    k1, k2, p1, p2 = params[4], params[5], params[6], params[7]
    du_t = (uv_px[:, 0] - cx) / fx
    dv_t = (uv_px[:, 1] - cy) / fy
    u = du_t.copy()
    v = dv_t.copy()
    for _ in range(iters):
        u2, v2, uv = u * u, v * v, u * v
        r2 = u2 + v2
        r4 = r2 * r2
        rad = 1.0 + k1 * r2 + k2 * r4
        f0 = u * rad + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2) - du_t
        f1 = v * rad + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * uv - dv_t
        if np.max(np.abs(f0)) < 1e-12 and np.max(np.abs(f1)) < 1e-12:
            break
        dr = k1 + 2.0 * k2 * r2
        j00 = rad + 2.0 * u2 * dr + 2.0 * p1 * v + 6.0 * p2 * u
        j01 = 2.0 * uv * dr + 2.0 * p1 * u + 2.0 * p2 * v
        j11 = rad + 2.0 * v2 * dr + 6.0 * p1 * v + 2.0 * p2 * u
        det = j00 * j11 - j01 * j01
        det = np.where(np.abs(det) < 1e-14, 1e-14, det)
        u -= np.clip((j11 * f0 - j01 * f1) / det, -0.5, 0.5)
        v -= np.clip((-j01 * f0 + j00 * f1) / det, -0.5, 0.5)
    rays = np.column_stack([u, v, np.ones_like(u)])
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    return rays


def load_trajectory(path):
    """Load trajectory (ns or sec, tx, ty, tz, qx, qy, qz, qw) -> (t_ns, pos, R_wb)."""
    d = np.loadtxt(path)
    if d.ndim == 1:
        d = d[None, :]
    ts = d[:, 0]
    t_ns = ts.astype(np.int64) if ts[0] > 1e8 else np.rint(ts * 1e9).astype(np.int64)
    _, uniq = np.unique(t_ns, return_index=True)
    d, t_ns = d[uniq], t_ns[uniq]
    pos = d[:, 1:4]
    quats = d[:, 4:8]
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
    return t_ns, pos, Rot.from_quat(quats)


def interpolate_poses(t_ns, pos, rots, query_ns):
    """Interpolate body poses world_from_imu at query_ns; returns (valid_mask, pos_q, R_q)."""
    valid = (query_ns >= t_ns[0]) & (query_ns <= t_ns[-1])
    out_p = np.zeros((len(query_ns), 3))
    out_R = np.broadcast_to(np.eye(3), (len(query_ns), 3, 3)).copy()
    if not np.any(valid):
        return valid, out_p, out_R
    qv = query_ns[valid].astype(np.float64)
    tf = t_ns.astype(np.float64)
    for k in range(3):
        out_p[valid, k] = np.interp(qv, tf, pos[:, k])
    slerp = Slerp(tf, rots)
    out_R[valid] = slerp(qv).as_matrix()
    return valid, out_p, out_R


def umeyama_sim3(src, dst, with_scale=True):
    """Find (s, R, t) minimizing ||s R src + t - dst||^2."""
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src - ms, dst - md
    cov = (dc.T @ sc) / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    if with_scale:
        var = np.mean(np.sum(sc * sc, axis=1))
        s = float(np.trace(np.diag(S) @ D) / max(var, 1e-12))
    else:
        s = 1.0
    t = md - s * (R @ ms)
    return s, R, t


def triangulate_rays(origins, dirs):
    """Least-squares ray intersection point for (M, 3) origins and unit dirs."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    I = np.eye(3)
    for o, d in zip(origins, dirs):
        P = I - np.outer(d, d)
        A += P
        b += P @ o
    try:
        return np.linalg.solve(A + 1e-9 * I, b)
    except np.linalg.LinAlgError:
        return None


def triangulate_cp_ransac(R_cw, t_cw, uv, params, max_err=4.0, n_trials=200):
    """RANSAC triangulation mimicking pycolmap.estimate_triangulation."""
    M = len(uv)
    if M < 2:
        return None, np.zeros(M, dtype=bool)
    rays_c = unproject_rttp(uv, params)
    # World origins and directions
    R_wc = np.transpose(R_cw, (0, 2, 1))
    origins = -np.einsum("nij,nj->ni", R_wc, t_cw)
    dirs = np.einsum("nij,nj->ni", R_wc, rays_c)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)

    rng = np.random.default_rng(42)
    best_inliers = np.zeros(M, dtype=bool)
    best_xyz = None
    best_cnt = 0

    # Deterministic spread pairs + random pairs
    pairs = []
    if M <= 25:
        for i in range(M):
            for j in range(i + 1, M):
                pairs.append((i, j))
    else:
        idx_lin = np.linspace(0, M - 1, 16, dtype=int)
        for a in range(len(idx_lin)):
            for b in range(a + 1, len(idx_lin)):
                pairs.append((int(idx_lin[a]), int(idx_lin[b])))
        for _ in range(n_trials):
            i, j = rng.choice(M, 2, replace=False)
            pairs.append((int(i), int(j)))

    for i, j in pairs:
        # Check parallax angle
        cos_a = float(np.clip(np.dot(dirs[i], dirs[j]), -1.0, 1.0))
        if abs(cos_a) > 0.99995:
            continue
        xyz = triangulate_rays(origins[[i, j]], dirs[[i, j]])
        if xyz is None or not np.all(np.isfinite(xyz)):
            continue
        pc = np.einsum("nij,j->ni", R_cw, xyz) + t_cw
        front = pc[:, 2] > 0.05
        if np.sum(front) < max(2, best_cnt):
            continue
        proj = project_rttp(pc, params)
        err = np.linalg.norm(proj - uv, axis=1)
        inl = front & (err < max_err)
        cnt = int(np.sum(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl
            best_xyz = xyz

    if best_cnt < 2:
        return None, np.zeros(M, dtype=bool)

    # Nonlinear refinement on inliers
    R_in, t_in, uv_in = R_cw[best_inliers], t_cw[best_inliers], uv[best_inliers]
    xyz0 = triangulate_rays(origins[best_inliers], dirs[best_inliers])
    if xyz0 is None:
        xyz0 = best_xyz

    def res_fn(x):
        pc = np.einsum("nij,j->ni", R_in, x) + t_in
        return (project_rttp(pc, params) - uv_in).ravel()

    sol = least_squares(res_fn, xyz0, method="lm", max_nfev=30)
    xyz = sol.x
    pc = np.einsum("nij,j->ni", R_cw, xyz) + t_cw
    err = np.linalg.norm(project_rttp(pc, params) - uv, axis=1)
    inl = (pc[:, 2] > 0.05) & (err < max_err)
    if np.sum(inl) < 2:
        return None, np.zeros(M, dtype=bool)
    return xyz, inl


def cp_score_from_errors(errs):
    xs = np.array([0.00, 0.05, 0.20, 0.50, 1.00, 2.00, 5.00, 10.00])
    ys = np.array([20.0, 20.0, 18.0, 15.0, 12.0, 8.0, 4.0, 0.0])
    e = np.nan_to_num(errs, nan=1e6)
    pts = np.interp(e, xs, ys, left=20.0, right=0.0)
    return float(100.0 * np.sum(pts) / (20.0 * len(e)))


def eval_cp(traj_path, seq_dir):
    seq_dir = Path(seq_dir)
    seq = seq_dir.name
    cp_json = seq_dir / "control_points" / f"{seq}.json"
    cal_json = seq_dir / "aria_calibration.json"
    if not cp_json.is_file():
        return None

    cp_data = json.load(open(cp_json))
    cal = json.load(open(cal_json))
    t_ns, pos, rots = load_trajectory(traj_path)

    cam_map = {"camera-slam-left": "cam0", "camera-slam-right": "cam1"}
    img_cam = {}
    img_ts = {}
    for aria_name, ckey in cam_map.items():
        for ts_str, im_name in cp_data["timestamps"].get(aria_name, {}).items():
            img_cam[im_name] = ckey
            img_ts[im_name] = int(ts_str)

    # Precompute T_b_s for cam0 and cam1 (T_b_s maps cam -> body)
    cam_Tbc = {}
    cam_params = {}
    for ckey in ("cam0", "cam1"):
        c = cal[ckey]
        q = c["T_b_s"]["qvec"]  # [x, y, z, w] in pycolmap / aria_calibration.json!
        R_bc = Rot.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
        t_bc = np.array(c["T_b_s"]["tvec"], dtype=np.float64)
        cam_Tbc[ckey] = (R_bc, t_bc)
        cam_params[ckey] = np.array(c["params"], dtype=np.float64)

    # Gather unique image timestamps needed
    all_imgs = list(cp_data["images"].keys())
    all_q_ns = np.array([int(cp_data["images"][im]["timestamp"]) for im in all_imgs], dtype=np.int64)
    valid, p_wb, R_wb = interpolate_poses(t_ns, pos, rots, all_q_ns)
    img_pose = {}
    for im, ok, pw, Rw in zip(all_imgs, valid, p_wb, R_wb):
        if not ok or im not in img_cam:
            continue
        ckey = img_cam[im]
        R_bc, t_bc = cam_Tbc[ckey]
        R_wc = Rw @ R_bc
        t_wc = Rw @ t_bc + pw
        R_cw = R_wc.T
        t_cw = -R_cw @ t_wc
        img_pose[im] = (ckey, R_cw, t_cw)

    # Triangulate each control point
    cps = []
    for geo_id, data in cp_data["control_points"].items():
        m = list(data["measurement"])
        u = list(data["uncertainty"])
        has_z = m[2] is not None
        if not has_z:
            m[2] = ORIGIN[2]
            u[2] = 1e9
        topo = np.array(m, dtype=np.float64) - ORIGIN
        inv_std = 1.0 / np.array(u, dtype=np.float64)
        # Group observations by camera (all cams share triangulation via rays)
        obs_R, obs_t, obs_uv, obs_ck = [], [], [], []
        for im in data["image_names"]:
            if im not in img_pose:
                continue
            ck, R_cw, t_cw = img_pose[im]
            obs_R.append(R_cw)
            obs_t.append(t_cw)
            obs_uv.append(cp_data["images"][im]["detection"])
            obs_ck.append(ck)
        if len(obs_uv) < 2:
            cps.append(dict(name=geo_id, topo=topo, inv_std=inv_std, has_z=has_z, tri=None, obs=[]))
            continue
        # Triangulate using cam-specific unprojection
        obs_R = np.array(obs_R)
        obs_t = np.array(obs_t)
        obs_uv = np.array(obs_uv, dtype=np.float64)
        # Note: separate rays per camera if mixed
        rays_c = np.zeros((len(obs_uv), 3))
        for ck in ("cam0", "cam1"):
            m_ck = np.array([c == ck for c in obs_ck])
            if np.any(m_ck):
                rays_c[m_ck] = unproject_rttp(obs_uv[m_ck], cam_params[ck])
        R_wc = np.transpose(obs_R, (0, 2, 1))
        origins = -np.einsum("nij,nj->ni", R_wc, obs_t)
        dirs = np.einsum("nij,nj->ni", R_wc, rays_c)
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)

        def eval_reproj(xyz):
            pc = np.einsum("nij,j->ni", obs_R, xyz) + obs_t
            proj = np.zeros_like(obs_uv)
            for ck in ("cam0", "cam1"):
                m_ck = np.array([c == ck for c in obs_ck])
                if np.any(m_ck):
                    proj[m_ck] = project_rttp(pc[m_ck], cam_params[ck])
            return pc[:, 2], np.linalg.norm(proj - obs_uv, axis=1), proj

        rng = np.random.default_rng(42)
        M = len(obs_uv)
        pairs = []
        idx_lin = np.unique(np.linspace(0, M - 1, min(M, 18), dtype=int))
        for a in range(len(idx_lin)):
            for b in range(a + 1, len(idx_lin)):
                pairs.append((int(idx_lin[a]), int(idx_lin[b])))
        for _ in range(min(200, M * M)):
            i, j = rng.choice(M, 2, replace=False)
            pairs.append((int(i), int(j)))
        best_cnt, best_inl, best_xyz = 0, np.zeros(M, bool), None
        for i, j in pairs:
            if abs(float(np.dot(dirs[i], dirs[j]))) > 0.99995:
                continue
            xyz = triangulate_rays(origins[[i, j]], dirs[[i, j]])
            if xyz is None or not np.all(np.isfinite(xyz)):
                continue
            zz, err, _ = eval_reproj(xyz)
            inl = (zz > 0.05) & (err < 4.0)
            c_ = int(np.sum(inl))
            if c_ > best_cnt:
                best_cnt, best_inl, best_xyz = c_, inl, xyz

        if best_cnt < 2:
            cps.append(dict(name=geo_id, topo=topo, inv_std=inv_std, has_z=has_z, tri=None, obs=[]))
            continue

        xyz0 = triangulate_rays(origins[best_inl], dirs[best_inl])
        if xyz0 is None:
            xyz0 = best_xyz
        in_idx = np.nonzero(best_inl)[0]

        def res_tri(x):
            pc = np.einsum("nij,j->ni", obs_R[in_idx], x) + obs_t[in_idx]
            out = np.zeros((len(in_idx), 2))
            for ck in ("cam0", "cam1"):
                m_ck = np.array([obs_ck[k] == ck for k in in_idx])
                if np.any(m_ck):
                    out[m_ck] = project_rttp(pc[m_ck], cam_params[ck]) - obs_uv[in_idx[m_ck]]
            return out.ravel()

        sol = least_squares(res_tri, xyz0, method="lm", max_nfev=30)
        xyz = sol.x
        zz, err, _ = eval_reproj(xyz)
        inl = (zz > 0.05) & (err < 4.0)
        in_idx = np.nonzero(inl)[0]
        obs_list = [(obs_ck[k], obs_R[k], obs_t[k], obs_uv[k]) for k in in_idx]
        cps.append(dict(name=geo_id, topo=topo, inv_std=inv_std, has_z=has_z, tri=xyz, obs=obs_list))

    # Initial robust Sim3 from CPs with height
    hz = [c for c in cps if c["tri"] is not None and c["has_z"]]
    if len(hz) < 3:
        return dict(cp_score=0.0, recall_1m=0.0, median_err=np.inf, scale=1.0, errors=[])
    src = np.array([c["tri"] for c in hz])
    dst = np.array([c["topo"] for c in hz])
    # RANSAC Sim3 (max_error = 5.0 m)
    best_s, best_R, best_t = umeyama_sim3(src, dst)
    best_in = -1
    best_cost = np.inf
    H = len(hz)
    rng = np.random.default_rng(0)
    combos = []
    if H <= 15:
        for i in range(H):
            for j in range(i + 1, H):
                for k in range(j + 1, H):
                    combos.append((i, j, k))
    else:
        for _ in range(500):
            combos.append(tuple(rng.choice(H, 3, replace=False)))
    for i, j, k in combos:
        s_, R_, t_ = umeyama_sim3(src[[i, j, k]], dst[[i, j, k]])
        if not np.isfinite(s_) or s_ < 0.2 or s_ > 5.0:
            continue
        e_ = np.linalg.norm(s_ * (src @ R_.T) + t_ - dst, axis=1)
        inl = e_ < 5.0
        cnt = int(np.sum(inl))
        cost = float(np.sum(np.minimum(e_, 5.0) ** 2))
        if cnt > best_in or (cnt == best_in and cost < best_cost):
            best_in, best_cost = cnt, cost
            if cnt >= 3:
                best_s, best_R, best_t = umeyama_sim3(src[inl], dst[inl])

    # Joint nonlinear refinement matching SparseEvalVariables:
    # variables = [rotvec(3), t(3), log_scale(1), tri_0(3), tri_1(3), ...]
    tri_cps = [c for c in cps if c["tri"] is not None]
    x0 = np.concatenate([
        Rot.from_matrix(best_R).as_rotvec(),
        best_t,
        [np.log(best_s)],
        *[c["tri"] for c in tri_cps],
    ])
    # Pre-pack observations per CP for fast vectorized residuals
    packed = []
    for c in tri_cps:
        by_ck = {}
        for ck, R_cw, t_cw, uv in c["obs"]:
            by_ck.setdefault(ck, [[], [], []])
            by_ck[ck][0].append(R_cw)
            by_ck[ck][1].append(t_cw)
            by_ck[ck][2].append(uv)
        packed.append({ck: (np.array(v[0]), np.array(v[1]), np.array(v[2])) for ck, v in by_ck.items()})

    def joint_res(x):
        Rm = Rot.from_rotvec(x[0:3]).as_matrix()
        tv = x[3:6]
        sc = np.exp(x[6])
        res = []
        for idx, c in enumerate(tri_cps):
            pt = x[7 + 3 * idx: 10 + 3 * idx]
            # Alignment residual: inv_std * (sc * R * pt + t - topo)
            res.append(c["inv_std"] * (sc * (Rm @ pt) + tv - c["topo"]))
            # Reprojection residuals (1 px sigma)
            for ck, (R_cw, t_cw, uv) in packed[idx].items():
                pc = np.einsum("nij,j->ni", R_cw, pt) + t_cw
                res.append((project_rttp(pc, cam_params[ck]) - uv).ravel())
        return np.concatenate(res)

    sol = least_squares(joint_res, x0, method="trf", ftol=1e-9, xtol=1e-9, max_nfev=80)
    xf = sol.x
    Rm = Rot.from_rotvec(xf[0:3]).as_matrix()
    tv = xf[3:6]
    sc = float(np.exp(xf[6]))

    errs = []
    idx = 0
    for c in cps:
        if c["tri"] is None:
            errs.append(np.nan)
        else:
            pt = xf[7 + 3 * idx: 10 + 3 * idx]
            idx += 1
            est = sc * (Rm @ pt) + tv
            errs.append(float(np.linalg.norm(est[:2] - c["topo"][:2])))
    errs = np.array(errs, dtype=np.float64)
    score = cp_score_from_errors(errs)
    r1 = float(100.0 * np.mean(np.nan_to_num(errs, nan=1e6) <= 1.0))
    fin = errs[np.isfinite(errs)]
    med = float(np.median(fin)) if len(fin) else np.inf
    return dict(cp_score=score, recall_1m=r1, median_err=med, scale=sc, errors=errs.tolist())


def eval_ate(traj_path, seq_dir):
    """Sim3 and SE3 ATE RMSE vs pgt.txt (aligned by timestamp)."""
    pgt_path = Path(seq_dir) / "pgt.txt"
    if not pgt_path.is_file():
        return None
    try:
        t_e, p_e, _ = load_trajectory(traj_path)
        t_g, p_g, r_g = load_trajectory(pgt_path)
    except Exception:
        return None
    # Intersect timestamps (interpolate estimate to GT timestamps inside overlap)
    valid = (t_g >= t_e[0]) & (t_g <= t_e[-1])
    if np.sum(valid) < 10:
        return None
    qg = t_g[valid].astype(np.float64)
    te = t_e.astype(np.float64)
    pe = np.column_stack([np.interp(qg, te, p_e[:, k]) for k in range(3)])
    pg = p_g[valid]
    s, R, t = umeyama_sim3(pe, pg, with_scale=True)
    e_sim3 = np.linalg.norm(s * (pe @ R.T) + t - pg, axis=1)
    _, R0, t0 = umeyama_sim3(pe, pg, with_scale=False)
    e_se3 = np.linalg.norm((pe @ R0.T) + t0 - pg, axis=1)
    return dict(
        sim3_ate=float(np.sqrt(np.mean(e_sim3 ** 2))),
        se3_ate=float(np.sqrt(np.mean(e_se3 ** 2))),
        sim3_scale=float(s),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("traj")
    ap.add_argument("seq_dir")
    args = ap.parse_args()
    cp = eval_cp(args.traj, args.seq_dir)
    ate = eval_ate(args.traj, args.seq_dir)
    if cp:
        print(f"CP Score: {cp['cp_score']:.2f} | R@1m: {cp['recall_1m']:.1f}% | med2D: {cp['median_err']:.3f}m | scale: {cp['scale']:.4f}")
    if ate:
        print(f"Sim3 ATE: {ate['sim3_ate']:.4f}m | SE3 ATE: {ate['se3_ate']:.4f}m | Sim3 scale: {ate['sim3_scale']:.4f}")
