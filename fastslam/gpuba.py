# gpuba.py: prototype GPU bundle adjustment for one window_ba window, called in-process by window_ba's WBA_GPUBA hook (gtsam_tbb env:
# gtsam + torch). Levenberg-Marquardt like GTSAM's defaults (lambda 1e-5, factor 10, lambda*I damping on every variable):
# - projection factors (GenericProjectionFactorCal3_S2, body_P_sensor, Huber 1.345 on px sigma): residuals, Jacobians, IRLS
#   weights and the Schur complement of the landmarks in torch (dev "cpu" float64 to check against GTSAM, "mps" float32 for speed)
# - every other factor (IMU, odometry, priors): GTSAM linearises them (sparseJacobian_), added to the reduced keyframe system
# - reduced system (15 per keyframe: pose 6, velocity 3, bias 6) solved dense; landmarks back-substituted
# Pose update is GTSAM's: T * Exp([w, v]) (checked: Pose3.retract == T * Expmap).
import os, sys, time, numpy as np, torch, gtsam, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bchol import BlockChol
torch.set_num_threads(int(os.environ.get("GPUBA_THREADS", 8)))   # the shell sets OMP_NUM_THREADS=1; the float64 CG operator is CPU work

HUBER = 1.345
MU = float(os.environ.get("GPUBA_MU", 1e-6))   # scaled-diagonal damping floor (GPU float32)
NFLOOR = [0]   # times the floor had to be raised (reported per run)
SQRT = os.environ.get("GPUBA_SQRT", "2")   # Schur assembly: 0 H_ll^-1 subtraction, 1 square-root (Z^T Z), 2 projection identity
REFINE = int(os.environ.get("GPUBA_REFINE", 2))


def skew(p):   # (n, 3) -> (n, 3, 3)
    z = torch.zeros_like(p[:, 0])
    return torch.stack([torch.stack([z, -p[:, 2], p[:, 1]], -1), torch.stack([p[:, 2], z, -p[:, 0]], -1),
                        torch.stack([-p[:, 1], p[:, 0], z], -1)], -2)


class Visual:
    """projection factors as arrays: obs i sees landmark li[i] from keyframe ki[i] through camera with K[i], body_P_sensor Tbs[i]"""
    def __init__(self, ki, li, uv, K, Tbs, px, dev, dt):
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
        self.ki, self.li = torch.as_tensor(ki, device=dev), torch.as_tensor(li, device=dev)
        self.uv, self.K, self.Rbs, self.tbs = t(uv), t(K), t(Tbs[:, :3, :3]), t(Tbs[:, :3, 3])
        self.px, self.dev, self.dt = px, dev, dt
        o = np.argsort(li, kind="stable"); cnt = np.bincount(li); st = np.r_[0, np.cumsum(cnt)]
        self.groups = []   # (landmarks, their observations (n_l, m)) per track length m
        pa, pb = [], []   # all ordered observation pairs of one landmark (the Schur fill-in), built once per window
        for m in np.unique(cnt):
            ls = np.nonzero(cnt == m)[0]
            idx = o[st[ls][:, None] + np.arange(m)]                     # (n_l, m) observations of each such landmark
            pa.append(np.repeat(idx, m, 1).ravel()); pb.append(np.tile(idx, (1, m)).ravel())
            self.groups.append((torch.as_tensor(ls, device=dev), torch.as_tensor(idx, device=dev)))
        self.pa, self.pb = torch.as_tensor(np.concatenate(pa), device=dev), torch.as_tensor(np.concatenate(pb), device=dev)

    def linearize(self, R, tw, P, jac=True):
        """R (nk,3,3), tw (nk,3) world_from_body; P (nl,3). Returns whitened residual r (n,2), sqrt IRLS weight, J_pose (n,2,6),
        J_point (n,2,3), robust error sum (GTSAM's Huber loss of the whitened distance)."""
        Rw, t_ = R[self.ki], tw[self.ki]
        pb = torch.einsum("nba,nb->na", Rw, P[self.li] - t_)                # body
        pc = torch.einsum("nba,nb->na", self.Rbs, pb - self.tbs)            # camera
        z = pc[:, 2]; front = z > 0
        zs = torch.where(front, z, torch.ones_like(z))
        fx, fy, s, cx, cy = self.K[:, 0, 0], self.K[:, 1, 1], self.K[:, 0, 1], self.K[:, 0, 2], self.K[:, 1, 2]
        xn, yn = pc[:, 0] / zs, pc[:, 1] / zs
        h = torch.stack([fx * xn + s * yn + cx, fy * yn + cy], -1)
        r = torch.where(front[:, None], h - self.uv, (2 * fx)[:, None].expand(-1, 2)) / self.px   # behind: GTSAM's 2 fx, no Jacobian
        d = r.norm(dim=1)
        err = torch.where(d <= HUBER, 0.5 * d * d, HUBER * d - 0.5 * HUBER ** 2).sum()
        sw = torch.where(d <= HUBER, torch.ones_like(d), torch.sqrt(HUBER / d.clamp_min(1e-30)))
        if not jac:
            return err
        Dp = torch.zeros(len(z), 2, 3, dtype=self.dt, device=self.dev)       # d h / d pc
        Dp[:, 0, 0], Dp[:, 0, 1], Dp[:, 0, 2] = fx / zs, s / zs, -(fx * xn + s * yn) / zs
        Dp[:, 1, 1], Dp[:, 1, 2] = fy / zs, -fy * yn / zs
        Dp = Dp * front[:, None, None] / self.px
        A = Dp @ self.Rbs.transpose(1, 2)                                    # d h / d pb
        Jx = torch.cat([A @ skew(pb), -A], 2)                                # pb' = pb + [pb]x w - v
        Jl = A @ Rw.transpose(1, 2)
        return r, sw, Jx, Jl, err


def mgs3(A):
    """(n, r, 3) -> orthonormal Q (n, r, 3) of its columns: Gram-Schmidt applied twice (CGS2), stable in float32"""
    q = []
    for j in range(3):
        v = A[:, :, j]
        for _ in range(2):
            for u in q:
                v = v - u * (u * v).sum(1, keepdim=True)
        q.append(v / v.norm(dim=1, keepdim=True).clamp_min(1e-30))
    return torch.stack(q, 2)


def sqrt_schur(vis, r, Jx, Jl, lam, nk):
    """reduced keyframe system by null-space projection (square-root BA): per landmark A = [Jl; sqrt(lam) I], E = [Jx; 0],
    Z = (I - QQ^T) E, S = sum Z^T Z, rhs = -sum Z^T (I - QQ^T) r. Equal to H_pp - H_pl H_ll^-1 H_lp exactly, but a sum of
    Gram matrices, so positive semi-definite in float32 too."""
    dt, dev = Jx.dtype, Jx.device
    S = torch.zeros(nk, nk, 6, 6, dtype=dt, device=dev); rp = torch.zeros(nk, 6, dtype=dt, device=dev)
    for ls, idx in vis.groups:
        n_l, m = idx.shape
        A = torch.cat([Jl[idx].reshape(n_l, 2 * m, 3), (lam ** 0.5) * torch.eye(3, dtype=dt, device=dev).expand(n_l, 3, 3)], 1)
        E = torch.zeros(n_l, 2 * m + 3, m, 6, dtype=dt, device=dev)
        E[:, torch.arange(2 * m, device=dev), torch.arange(m, device=dev).repeat_interleave(2)] = Jx[idx].reshape(n_l, 2 * m, 6)
        E = E.reshape(n_l, 2 * m + 3, 6 * m)
        rr = torch.cat([r[idx].reshape(n_l, 2 * m), torch.zeros(n_l, 3, dtype=dt, device=dev)], 1)
        Q = mgs3(A)
        Z = E - Q @ (Q.transpose(1, 2) @ E)
        rz = rr - (Q @ (Q.transpose(1, 2) @ rr[:, :, None]))[:, :, 0]
        blk = (Z.transpose(1, 2) @ Z).reshape(n_l, m, 6, m, 6).permute(0, 1, 3, 2, 4)      # (n_l, m, m, 6, 6)
        k = vis.ki[idx]                                                                   # (n_l, m) keyframe of each obs
        S.index_put_((k[:, :, None].expand(n_l, m, m).reshape(-1), k[:, None, :].expand(n_l, m, m).reshape(-1)),
                     blk.reshape(-1, 6, 6), accumulate=True)
        rp.index_add_(0, k.reshape(-1), -(Z.transpose(1, 2) @ rz[:, :, None]).reshape(n_l * m, 6))
    return S, rp


def qbasis(vis, Jl, lam, nl):
    """per landmark, the orthonormal basis Q of A = [Jl; sqrt(lam) I] (CGS2), returned per observation: (n, 2, 3) rows of Q"""
    dt, dev = Jl.dtype, Jl.device; Qo = torch.zeros(len(Jl), 2, 3, dtype=dt, device=dev)
    for ls, idx in vis.groups:
        n_l, m = idx.shape
        A = torch.cat([Jl[idx].reshape(n_l, 2 * m, 3), (lam ** 0.5) * torch.eye(3, dtype=dt, device=dev).expand(n_l, 3, 3)], 1)
        Qo[idx.reshape(-1)] = mgs3(A)[:, :2 * m].reshape(n_l * m, 2, 3)
    return Qo


def proj_schur(vis, r, Jx, Jl, lam, nk, nl):
    """S = sum Jx^T Jx - W^T W with W = Q^T E per landmark (the projection identity Z^T Z = E^T E - (Q^T E)^T (Q^T E)):
    the same pair structure and cost as the H_ll^-1 form, but no inverse of a near-singular H_ll (orthonormal Q)"""
    dt, dev = Jx.dtype, Jx.device
    Qo = qbasis(vis, Jl, lam, nl)
    W = Qo.transpose(1, 2) @ Jx                                                   # (n, 3, 6)
    qr = torch.zeros(nl, 3, dtype=dt, device=dev).index_add_(0, vis.li, torch.einsum("nai,na->ni", Qo, r))   # Q^T r per landmark
    S = torch.zeros(nk, nk, 6, 6, dtype=dt, device=dev)
    S.index_put_((vis.ki, vis.ki), Jx.transpose(1, 2) @ Jx, accumulate=True)
    CH = 1 << 21
    for a in range(0, len(vis.pa), CH):
        pa, pb = vis.pa[a:a + CH], vis.pb[a:a + CH]
        S.index_put_((vis.ki[pa], vis.ki[pb]), -(W[pa].transpose(1, 2) @ W[pb]), accumulate=True)
    rp = -(torch.zeros(nk, 6, dtype=dt, device=dev).index_add_(0, vis.ki, torch.einsum("nai,na->ni", Jx, r))
           - torch.zeros(nk, 6, dtype=dt, device=dev).index_add_(0, vis.ki, torch.einsum("nai,na->ni", W, qr[vis.li])))
    return S, rp


def kf_arrays(vals, ks, X):
    T = np.stack([vals.atPose3(X(k)).matrix() for k in ks]); return T[:, :3, :3], T[:, :3, 3]


def nonvisual(gnv, vals, keys, D):
    """GTSAM linearisation of the non-projection factors -> (H, rhs) on the 15-per-keyframe ordering, dense float64"""
    lin = gnv.linearize(vals)
    I, J, V = lin.sparseJacobian_()   # columns in sorted-key order (GTSAM's Ordering(keys())), last column b; 1-based
    I, J = I.astype(int) - 1, J.astype(int) - 1
    dim = {k: (6, 3, 6)[i % 3] for i, k in enumerate(keys)}
    mine = {k: 15 * (i // 3) + (0, 6, 9)[i % 3] for i, k in enumerate(keys)}
    col, off = np.empty(D + 1, int), 0
    for k in sorted(keys):
        col[off:off + dim[k]] = mine[k] + np.arange(dim[k]); off += dim[k]
    col[D] = D
    J = col[J]
    nr = I.max() + 1
    A = sp.csr_matrix((V, (I, J)), shape=(nr, D + 1))
    Ab, b = A[:, :D], np.asarray(A[:, D].todense()).ravel()
    return (Ab.T @ Ab).toarray(), Ab.T @ b                                  # normal equations of ||A d - b||^2


def solve_window(g, vals, ks, X, V, B, L, lm_keys, vis_args, iters=15, rtol=1e-5, dev="cpu", log=print):
    """LM on the window's graph; returns (Values, final error, iterations, seconds)"""
    t0 = time.time(); dt = torch.float64 if dev == "cpu" else torch.float32
    gnv = gtsam.NonlinearFactorGraph()
    for i in range(g.size()):
        f = g.at(i)
        if "ProjectionFactor" not in type(f).__name__ and "TriangulationFactor" not in type(f).__name__:
            gnv.add(f)
    vis = Visual(*vis_args, dev=dev, dt=dt)
    nk, nl = len(ks), len(lm_keys); D = 15 * nk
    keys = [x for k in ks for x in (X(k), V(k), B(k))]
    kfv = gtsam.Values()
    for k in keys:
        kfv.insert(k, vals.atPose3(k) if gtsam.Symbol(k).chr() == ord("x") else vals.atVector(k) if gtsam.Symbol(k).chr() == ord("v") else vals.atConstantBias(k))
    P = torch.as_tensor(np.stack([vals.atPoint3(l) for l in lm_keys]), dtype=dt, device=dev)
    T = lambda x: torch.as_tensor(x, dtype=dt, device=dev)
    def total(kfv, P):
        R, tw = kf_arrays(kfv, ks, X)
        return gnv.error(kfv) + float(vis.linearize(T(R), T(tw), P, jac=False))
    err, lam, it = total(kfv, P), 1e-5, 0
    log(f"  gpuba[{dev}]: start error {err:.6g} (GTSAM {g.error(vals):.6g}), {len(vis.ki)} obs, {nl} landmarks, {nk} kfs, "
        f"{len(vis.pa)} Schur pairs; setup {time.time() - t0:.2f} s")
    TM = dict(nonvis=0.0, visual=0.0, schur=0.0, solve=0.0, update=0.0)
    sync = (lambda: torch.mps.synchronize()) if dev == "mps" else (lambda: None)
    while it < iters:
        ta = time.time(); Hn, bn = nonvisual(gnv, kfv, keys, D); TM["nonvis"] += time.time() - ta
        ta = time.time(); R, tw = kf_arrays(kfv, ks, X)
        r, sw, Jx, Jl, _ = vis.linearize(T(R), T(tw), P)
        r, Jx, Jl = r * sw[:, None], Jx * sw[:, None, None], Jl * sw[:, None, None]
        Hpp = torch.zeros(nk, 6, 6, dtype=dt, device=dev).index_add_(0, vis.ki, Jx.transpose(1, 2) @ Jx)
        gp = torch.zeros(nk, 6, dtype=dt, device=dev).index_add_(0, vis.ki, torch.einsum("nai,na->ni", Jx, r))
        Hll0 = torch.zeros(nl, 3, 3, dtype=dt, device=dev).index_add_(0, vis.li, Jl.transpose(1, 2) @ Jl)
        gl = torch.zeros(nl, 3, dtype=dt, device=dev).index_add_(0, vis.li, torch.einsum("nai,na->ni", Jl, r))
        Hxl = Jx.transpose(1, 2) @ Jl                                         # (n, 6, 3)
        sync(); TM["visual"] += time.time() - ta
        while True:   # inner LM loop: same linearisation, more damping until the step lowers the error
            ta = time.time()
            Hli = torch.linalg.inv(Hll0 + lam * torch.eye(3, dtype=dt, device=dev))
            Y = Hxl @ Hli[vis.li]                                             # (n, 6, 3)
            sync(); TM['inv+Y'] = TM.get('inv+Y', 0) + time.time() - ta; tb = time.time()
            if SQRT == "2":
                S, rp = proj_schur(vis, r, Jx, Jl, lam, nk, nl)
            elif SQRT == "1":
                S, rp = sqrt_schur(vis, r, Jx, Jl, lam, nk)
            else:
              S = torch.zeros(nk, nk, 6, 6, dtype=dt, device=dev)
              S.index_put_((torch.arange(nk, device=dev), torch.arange(nk, device=dev)), Hpp, accumulate=True)
              CH = 1 << 21
              for a in range(0, len(vis.pa), CH):
                  pa, pb = vis.pa[a:a + CH], vis.pb[a:a + CH]
                  S.index_put_((vis.ki[pa], vis.ki[pb]), -(Y[pa] @ Hxl[pb].transpose(1, 2)), accumulate=True)
              rp = -(gp - torch.zeros(nk, 6, dtype=dt, device=dev).index_add_(0, vis.ki, torch.einsum("nij,nj->ni", Y, gl[vis.li])))
            sync(); TM['pairs'] = TM.get('pairs', 0) + time.time() - tb; tb = time.time()
            Sf = torch.zeros(D, D, dtype=dt, device=dev)
            pidx = (15 * torch.arange(nk, device=dev)[:, None] + torch.arange(6, device=dev)).ravel()
            Sf[pidx[:, None], pidx[None, :]] = S.permute(0, 2, 1, 3).reshape(6 * nk, 6 * nk)
            Sf += T(Hn) + lam * torch.eye(D, dtype=dt, device=dev)
            rhs = T(bn).clone(); rhs[pidx] += rp.ravel()
            sync(); TM["schur"] += time.time() - ta; ta = time.time()
            sc = Sf.diagonal().rsqrt()                                        # Jacobi scaling: same step, unit diagonal for float32
            if os.environ.get("GPUBA_COND") and it == 0 and lam == 1e-5:   # diagnosis: conditioning of the scaled reduced system, and float32's view of it
                Ss = (Sf * sc[:, None] * sc[None, :]).cpu().double().numpy(); ev = np.linalg.eigvalsh(Ss)
                ev32 = np.linalg.eigvalsh(Ss.astype(np.float32).astype(np.float64))
                cl = torch.linalg.cond(Hll0.cpu().double() + lam * torch.eye(3, dtype=torch.float64))
                log(f"  gpuba[{dev}] scaled reduced system: eig min {ev[0]:.3e} max {ev[-1]:.3e} cond {ev[-1] / ev[0]:.2e}; "
                    f"rounded to f32: min {ev32[0]:.3e}; landmark Hll cond median {cl.median():.1e} max {cl.max():.1e}, >1e6: {int((cl > 1e6).sum())}")
            Ss = Sf * sc[:, None] * sc[None, :]
            mu = MU if dev != "cpu" or os.environ.get("GPUBA_MU_CPU") else 0.0   # damping floor in the scaled system: float32
            Ss.diagonal().add_(mu)                                            # cannot factor cond ~3e9 (R_04 window 30)
            Lc, info = torch.linalg.cholesky_ex(Ss)
            while int(info) and mu < 1e-1:                                    # not positive definite in float32: more floor
                Ss.diagonal().add_(9 * max(mu, 1e-7)); mu = 10 * max(mu, 1e-7); Lc, info = torch.linalg.cholesky_ex(Ss); NFLOOR[0] += 1; print(f"  gpuba: floor raised to {mu:g}", flush=True)
            if int(info):
                raise RuntimeError("gpuba: reduced system not positive definite")
            Fc = BlockChol.from_L(Lc) if dev == "mps" else None               # MPS cholesky_solve: 1.4 s per call at n = 7215
            cs = (lambda v: Fc.solve(v)) if Fc else (lambda v: torch.cholesky_solve(v[:, None], Lc)[:, 0])
            bs = rhs * sc; y = cs(bs)
            for _ in range(REFINE):                                           # iterative refinement in the working precision
                y = y + cs(bs - Ss @ y)
            dx = y * sc
            dpose = dx[pidx].reshape(nk, 6)
            dl = torch.einsum("nij,nj->ni", Hli, -gl - torch.zeros(nl, 3, dtype=dt, device=dev).index_add_(
                0, vis.li, torch.einsum("nji,nj->ni", Hxl, dpose[vis.ki])))
            sync(); TM["solve"] += time.time() - ta; ta = time.time()
            vv = gtsam.VectorValues(); dxn = dx.cpu().double().numpy()
            for i, k in enumerate(keys):
                vv.insert(k, dxn[15 * (i // 3) + (0, 6, 9)[i % 3]:][: (6, 3, 6)[i % 3]])
            kfn, Pn = kfv.retract(vv), P + dl
            en = total(kfn, Pn); TM["update"] += time.time() - ta
            if en < err:
                rel = (err - en) / err; kfv, P, err = kfn, Pn, en; lam = max(lam / 10, 1e-10); break
            lam *= 10
            if lam > 1e5:
                rel = 0; break
        it += 1
        if rel < rtol:
            break
    sec = time.time() - t0
    log(f"  gpuba[{dev}]: final error {err:.6g} in {it} iterations, {sec:.2f} s | " + " ".join(f"{k} {v:.2f}" for k, v in TM.items()))
    out = gtsam.Values(kfv)
    for l, p in zip(lm_keys, P.cpu().double().numpy()):
        out.insert(l, gtsam.Point3(*p))
    return out, err, it, sec


def check_jacobians(g, vals, vis_args, X, n=200, log=print):
    """compare this module's whitened residual and Jacobians with GTSAM's own linearisation, on the first n projection factors"""
    ki, li, uv, K, Tbs, px, ks, lm_keys = vis_args
    vis = Visual(ki, li, uv, K, Tbs, px, "cpu", torch.float64)
    R, tw = kf_arrays(vals, ks, X)
    P = torch.as_tensor(np.stack([vals.atPoint3(l) for l in lm_keys]))
    r, sw, Jx, Jl, _ = vis.linearize(torch.as_tensor(R), torch.as_tensor(tw), P)
    j, worst = 0, 0.0
    for i in range(g.size()):
        f = g.at(i)
        if "ProjectionFactor" not in type(f).__name__ and "TriangulationFactor" not in type(f).__name__:
            continue
        A, b = f.linearize(vals).jacobian()                                # whitened, robust-weighted; b = -r
        mine = np.c_[(Jx[j] * sw[j]).numpy(), (Jl[j] * sw[j]).numpy()]
        worst = max(worst, np.abs(A - mine).max() / (1 + np.abs(A).max()), np.abs(b + (r[j] * sw[j]).numpy()).max())
        j += 1
        if j >= n:
            break
    log(f"  gpuba: Jacobian/residual check on {j} projection factors: worst relative difference {worst:.2e}")
    return worst


def solve_window_mix(g, vals, ks, X, V, B, L, lm_keys, vis_args, iters=15, rtol=1e-5, log=print, cg_tol=float(os.environ.get("GPUBA_CGTOL", 1e-10)), cg_max=300,
                     fixed=None):
    """Mixed precision: the LM step is the exact float64 solution of GTSAM's damped system (H + lam I), found by preconditioned
    conjugate gradients on the CPU with a matrix-free float64 Schur operator; the GPU's float32 factor of the reduced system
    (with the damping floor MU it needs) is only the preconditioner, so the floor changes CG's speed, not the step.
    fixed: (R (nf, 3, 3), t (nf, 3)) world_from_body of keyframes held at their estimate (window_ba --local); observations with
    ki >= len(ks) are from these, constrain their landmark only (zero pose Jacobian), as GTSAM's TriangulationFactor."""
    t0 = time.time(); f64 = torch.float64; mps = "mps"
    gnv = gtsam.NonlinearFactorGraph()
    for i in range(g.size()):
        f = g.at(i)
        if "ProjectionFactor" not in type(f).__name__ and "TriangulationFactor" not in type(f).__name__:
            gnv.add(f)
    v64, v32 = Visual(*vis_args, dev="cpu", dt=f64), Visual(*vis_args, dev=mps, dt=torch.float32)
    nk, nl = len(ks), len(lm_keys); D = 15 * nk
    Rf, tf_ = (np.zeros((0, 3, 3)), np.zeros((0, 3))) if fixed is None else fixed; nf = len(Rf); nkt = nk + nf
    act = (v64.ki < nk).to(f64)[:, None, None]
    kfa = lambda kv: tuple(torch.as_tensor(np.concatenate([u, w])) for u, w in zip(kf_arrays(kv, ks, X), (Rf, tf_)))
    padp = lambda xp: torch.cat([xp, torch.zeros(nf, 6, dtype=f64)])
    keys = [x for k in ks for x in (X(k), V(k), B(k))]
    kfv = gtsam.Values()
    for k in keys:
        c = gtsam.Symbol(k).chr()
        kfv.insert(k, vals.atPose3(k) if c == ord("x") else vals.atVector(k) if c == ord("v") else vals.atConstantBias(k))
    P = torch.as_tensor(np.stack([vals.atPoint3(l) for l in lm_keys]), dtype=f64)
    pidx = (15 * torch.arange(nk)[:, None] + torch.arange(6)).ravel(); pidx_g = pidx.to(mps)
    def total(kfv, P):
        R, tw = kfa(kfv)
        return gnv.error(kfv) + float(v64.linearize(R, tw, P, jac=False))
    err, lam, it, ncg = total(kfv, P), 1e-5, 0, []
    log(f"  gpuba[mix]: start error {err:.6g} (GTSAM {g.error(vals):.6g}), {len(v64.ki)} obs, {nl} landmarks, {nk} kfs")
    TM = dict(nonvis=0.0, lin=0.0, precond=0.0, cg=0.0, update=0.0)
    while it < iters:
        ta = time.time(); An, bn_ = nonvisual_sparse(gnv, kfv, keys, D); Hn = (An.T @ An).tocsr(); bn = An.T @ bn_
        TM["nonvis"] += time.time() - ta; ta = time.time()
        R, tw = kfa(kfv)
        r, sw, Jx, Jl, _ = v64.linearize(R, tw, P)
        r, Jx, Jl = r * sw[:, None], Jx * sw[:, None, None] * act, Jl * sw[:, None, None]
        Hll0 = torch.zeros(nl, 3, 3, dtype=f64).index_add_(0, v64.li, Jl.transpose(1, 2) @ Jl)
        gl = torch.zeros(nl, 3, dtype=f64).index_add_(0, v64.li, torch.einsum("nai,na->ni", Jl, r))
        r32, Jx32, Jl32 = r.float().to(mps), Jx.float().to(mps), Jl.float().to(mps)   # preconditioner input
        Hn32 = Hn.tocoo(); Hn_i = torch.as_tensor(np.c_[Hn32.row, Hn32.col].T, device=mps); Hn_v = torch.as_tensor(Hn32.data, dtype=torch.float32, device=mps)
        TM["lin"] += time.time() - ta
        while True:
            ta = time.time()
            Hli = torch.linalg.inv(Hll0 + lam * torch.eye(3, dtype=f64))
            def Smv(x):   # (H_nv + lam I) x + (Hpp - Hpl Hll^-1 Hlp) x on the poses, float64, matrix-free
                xp = padp(x[pidx].view(nk, 6))
                u = torch.einsum("nab,nb->na", Jx, xp[v64.ki])
                s = torch.einsum("lij,lj->li", Hli, torch.zeros(nl, 3, dtype=f64).index_add_(0, v64.li, torch.einsum("nai,na->ni", Jl, u)))
                u = u - torch.einsum("nai,ni->na", Jl, s[v64.li])
                y = torch.as_tensor(Hn @ x.numpy()) + lam * x
                y[pidx] += torch.zeros(nkt, 6, dtype=f64).index_add_(0, v64.ki, torch.einsum("nai,na->ni", Jx, u))[:nk].ravel()
                return y
            s0 = torch.einsum("lij,lj->li", Hli, gl)
            b = torch.as_tensor(bn).clone()
            b[pidx] -= torch.zeros(nkt, 6, dtype=f64).index_add_(0, v64.ki, torch.einsum("nai,na->ni", Jx, r - torch.einsum("nai,ni->na", Jl, s0[v64.li])))[:nk].ravel()
            # preconditioner: float32 reduced system on the GPU (projection Schur), Jacobi-scaled, floored, factored
            S, _ = proj_schur(v32, r32, Jx32, Jl32, lam, nkt, nl); S = S[:nk, :nk]
            Sf = torch.zeros(D, D, dtype=torch.float32, device=mps)
            Sf[pidx_g[:, None], pidx_g[None, :]] = S.permute(0, 2, 1, 3).reshape(6 * nk, 6 * nk)
            Sf.index_put_((Hn_i[0], Hn_i[1]), Hn_v, accumulate=True); Sf.diagonal().add_(lam)
            sc = Sf.diagonal().rsqrt(); Ss = Sf * sc[:, None] * sc[None, :]; mu = MU
            Ss.diagonal().add_(mu); Lc, info = torch.linalg.cholesky_ex(Ss)
            while int(info) and mu < 1e-1:
                Ss.diagonal().add_(9 * mu); mu *= 10; Lc, info = torch.linalg.cholesky_ex(Ss); NFLOOR[0] += 1
            Fc = BlockChol.from_L(Lc); sc64 = sc.cpu().double()
            Minv = lambda v: (Fc.solve((v * sc64).float().to(mps)).cpu().double() * sc64)
            torch.mps.synchronize(); TM["precond"] += time.time() - ta; ta = time.time()
            x = Minv(b); res = b - Smv(x); z = Minv(res); p_ = z.clone(); rz = res @ z; bn2 = b.norm(); k = 0
            while res.norm() > cg_tol * bn2 and k < cg_max:   # preconditioned CG, float64
                Ap = Smv(p_); al = rz / (p_ @ Ap); x += al * p_; res -= al * Ap
                z = Minv(res); rz2 = res @ z; p_ = z + (rz2 / rz) * p_; rz = rz2; k += 1
            ncg.append(k); dx = x
            dpose = padp(dx[pidx].reshape(nk, 6))
            dl = -torch.einsum("nij,nj->ni", Hli, gl + torch.zeros(nl, 3, dtype=f64).index_add_(0, v64.li, torch.einsum("nai,na->ni", Jl, torch.einsum("nab,nb->na", Jx, dpose[v64.ki]))))
            TM["cg"] += time.time() - ta; ta = time.time()
            vv = gtsam.VectorValues(); dxn = dx.numpy()
            for i, kk in enumerate(keys):
                vv.insert(kk, dxn[15 * (i // 3) + (0, 6, 9)[i % 3]:][: (6, 3, 6)[i % 3]])
            kfn, Pn = kfv.retract(vv), P + dl
            en = total(kfn, Pn); TM["update"] += time.time() - ta
            if en < err:
                rel = (err - en) / err; kfv, P, err = kfn, Pn, en; lam = max(lam / 10, 1e-10); break
            lam *= 10
            if lam > 1e5:
                rel = 0; break
        it += 1
        if rel < rtol:
            break
    sec = time.time() - t0
    log(f"  gpuba[mix]: final error {err:.6g} in {it} iterations, {sec:.2f} s, CG iterations per step {ncg} | " + " ".join(f"{k} {v:.2f}" for k, v in TM.items()))
    out = gtsam.Values(kfv)
    for l, p in zip(lm_keys, P.numpy()):
        out.insert(l, gtsam.Point3(*p))
    return out, err, it, sec


def nonvisual_sparse(gnv, vals, keys, D):
    """as nonvisual(), but returns the sparse whitened Jacobian A (rows x D) and b, so H = A^T A stays sparse"""
    lin = gnv.linearize(vals)
    I, J, Vv = lin.sparseJacobian_()
    I, J = I.astype(int) - 1, J.astype(int) - 1
    dim = {k: (6, 3, 6)[i % 3] for i, k in enumerate(keys)}
    mine = {k: 15 * (i // 3) + (0, 6, 9)[i % 3] for i, k in enumerate(keys)}
    col, off = np.empty(D + 1, int), 0
    for k in sorted(keys):
        col[off:off + dim[k]] = mine[k] + np.arange(dim[k]); off += dim[k]
    col[D] = D
    A = sp.csr_matrix((Vv, (I, col[J])), shape=(I.max() + 1, D + 1))
    return A[:, :D], np.asarray(A[:, D].todense()).ravel()
