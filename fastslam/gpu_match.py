"""GPU (MPS) keyframe matching for maslam/window_ba.py (--verify gpu): the same ratio-test SIFT matches as ratio_matches, and an
essential-matrix check that replaces OpenCV's 5-point RANSAC (92% of matching time) with a batched one over all pairs at once.

The rotation between two keyframes comes from their current (VIO) poses, so a hypothesis needs only the translation direction:
two matches give it in closed form (t is orthogonal to x_i x R x_j for every inlier), so 128 samples per pair reach 0.999
confidence down to a 21% inlier rate (5-point RANSAC needs thousands). The best hypothesis is then refined in all 5 degrees of
freedom (rotation too, so pose drift over long gaps is absorbed) by Gauss-Newton on the Sampson error of its 2 px inliers, and
the inliers are those within 1 px, as cv2.findEssentialMat(..., 0.999, 1.0)."""
import numpy as np
import torch

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HYP, GATE, MIN_INL, PAD = 128, 1.0, 15, 1536
GATES = (4.0, 3.0, 2.0, 1.5)   # px: hypothesis scoring, then the inlier set each Gauss-Newton step refines (a 0.5 deg prior error is 2 px)


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1), torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def expm(w):
    """Rodrigues, batched (..., 3) -> (..., 3, 3)"""
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)[..., None]
    K = skew(w / th[..., 0])
    I = torch.eye(3, device=w.device).expand(K.shape)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def sampson(E, xi, xj):
    """Sampson distance^2 of x_i^T E x_j = 0; E (P, [H,] 3, 3), xi/xj (P, M, 3) normalised -> (P, [H,] M)"""
    if E.dim() == 4:
        Exj = torch.einsum("phab,pmb->phma", E, xj); Etxi = torch.einsum("phba,pmb->phma", E, xi)
        num = torch.einsum("pma,phma->phm", xi, Exj) ** 2
    else:
        Exj = torch.einsum("pab,pmb->pma", E, xj); Etxi = torch.einsum("pba,pmb->pma", E, xi)
        num = torch.einsum("pma,pma->pm", xi, Exj) ** 2
    return num / (Exj[..., 0] ** 2 + Exj[..., 1] ** 2 + Etxi[..., 0] ** 2 + Etxi[..., 1] ** 2).clamp_min(1e-18)


def sampson_signed(E, xi, xj):
    """signed Sampson residual (P, 3, 3) x (P, M, 3): smooth through zero, unlike sqrt(sampson), so Gauss-Newton can use it"""
    Exj = torch.einsum("pab,pmb->pma", E, xj); Etxi = torch.einsum("pba,pmb->pma", E, xi)
    return torch.einsum("pma,pma->pm", xi, Exj) / (Exj[..., 0] ** 2 + Exj[..., 1] ** 2 + Etxi[..., 0] ** 2 + Etxi[..., 1] ** 2).clamp_min(1e-18).sqrt()


def knn_ratio(Q, T, nq, nt):
    """ratio-test nearest neighbours, batched: Q (P, PAD, 128) query, T (P, PAD, 128) train, valid counts nq/nt (P,)
    -> nn index (P, PAD), ok (P, PAD), as ratio_matches (squared distances, 0.8 on the distances)"""
    d2 = (Q * Q).sum(-1)[:, :, None] + (T * T).sum(-1)[:, None] - 2 * Q @ T.transpose(1, 2)
    col = torch.arange(T.shape[1], device=DEV)[None, None]
    d2 = torch.where(col < nt[:, None, None], d2, torch.full_like(d2, float("inf")))
    v, ix = d2.topk(2, dim=2, largest=False)
    dd = v.clamp_min(0).sqrt()
    row = torch.arange(Q.shape[1], device=DEV)[None]
    return ix[..., 0], (dd[..., 0] < 0.8 * dd[..., 1]) & (row < nq[:, None])


def verify(xi, xj, valid, R0, f, gen, gates=GATES, rot=False):
    """xi/xj (P, M, 3) normalised rays of the ratio matches (keyframe i / j), valid (P, M), R0 (P, 3, 3) prior rotation with
    x_i ~ R0 x_j (+ t) -> inlier mask (P, M) at GATE px for focal f (f: scalar or (P,)); rot: also the refined rotation (P, 3, 3)"""
    f = torch.as_tensor(f, dtype=torch.float32, device=DEV).reshape(-1, 1, 1)[:, 0]
    P, M = valid.shape
    a = torch.cross(xi, torch.einsum("pab,pmb->pma", R0, xj), dim=-1)            # t . a_k = 0 for inliers
    nv = valid.sum(1).clamp_min(2)
    s = (torch.rand(P, HYP, 2, generator=gen, device="cpu").to(DEV) * nv[:, None, None]).long()   # 2 random valid matches
    order = torch.argsort((~valid).float(), dim=1, stable=True)                    # valid matches first
    s = torch.gather(order, 1, s.view(P, -1)).view(P, HYP, 2)
    a1 = torch.gather(a, 1, s[..., 0:1].expand(P, HYP, 3)); a2 = torch.gather(a, 1, s[..., 1:2].expand(P, HYP, 3))
    t = torch.cross(a1, a2, dim=-1); tn = t.norm(dim=-1, keepdim=True)
    good = tn[..., 0] > 1e-3 * a1.norm(dim=-1) * a2.norm(dim=-1)                   # near-parallel a's: t undefined, E ~ 0 passes all
    t = t / tn.clamp_min(1e-12)
    E = skew(t) @ R0[:, None]
    g0 = ((gates[0] / f) ** 2)[:, :, None] if f.numel() > 1 else (gates[0] / f) ** 2
    score = torch.where(good, ((sampson(E, xi, xj) < g0) & valid[:, None]).sum(-1), -1)
    g0 = g0[:, 0] if f.numel() > 1 else g0
    best = score.argmax(1)
    tb = t[torch.arange(P), best]
    inl = (sampson(skew(tb) @ R0, xi, xj) < g0) & valid
    # Gauss-Newton on (rotation increment w, translation in the tangent plane of t): Sampson residuals of the 2 px inliers
    w = torch.zeros(P, 3, device=DEV)
    for gate in gates[1:] + (gates[-1],):
        e1 = torch.cross(tb, torch.where(tb[:, :1].abs() < 0.9, torch.tensor([[1., 0, 0]], device=DEV), torch.tensor([[0., 1, 0]], device=DEV)), dim=-1)
        e1 = e1 / e1.norm(dim=-1, keepdim=True); e2 = torch.cross(tb, e1, dim=-1)

        def res(dw, db):
            tt = tb + db[:, :1] * e1 + db[:, 1:] * e2; tt = tt / tt.norm(dim=-1, keepdim=True)
            return sampson_signed(skew(tt) @ (expm(w + dw) @ R0), xi, xj) * inl
        z3, z2 = torch.zeros(P, 3, device=DEV), torch.zeros(P, 2, device=DEV)
        r0 = res(z3, z2); h = 1e-5
        J = torch.stack([(res(z3 + h * torch.eye(3, device=DEV)[k], z2) - r0) / h for k in range(3)] +
                        [(res(z3, z2 + h * torch.eye(2, device=DEV)[k]) - r0) / h for k in range(2)], -1)   # (P, M, 5)
        A = J.transpose(1, 2) @ J + 1e-9 * torch.eye(5, device=DEV); b = -(J.transpose(1, 2) @ r0[..., None])
        sol, info = torch.linalg.solve_ex(A.cpu().double(), b.cpu().double())   # 5x5 per pair on the CPU (MPS lacks batched solve)
        dx = torch.where((info == 0)[:, None], sol[..., 0], 0).float().to(DEV)   # no inliers left: singular, keep the hypothesis
        w = w + dx[:, :3]
        tb = tb + dx[:, 3:4] * e1 + dx[:, 4:5] * e2; tb = tb / tb.norm(dim=-1, keepdim=True)
        inl = (sampson(skew(tb) @ (expm(w) @ R0), xi, xj) < (gate / f) ** 2) & valid
    inl = (sampson(skew(tb) @ (expm(w) @ R0), xi, xj) < (GATE / f) ** 2) & valid
    return (inl, expm(w) @ R0) if rot else inl


GATES_LOOP = (12.0, 6.0, 3.0, 1.5)   # px: loop candidates carry the walk's drift (lc_verify allows 10 deg of rotation disagreement)


def verify_loops(cands, gen):
    """cands [(fa, fb, Ka, Kb, R_ba)]: SIFT features of keyframe-camera a and b, intrinsics, prior rotation (x_b ~ R_ba x_a).
    -> per candidate None or (n, 2) int (idx in a, idx in b), as window_ba.lc_verify: mutual best match with the 0.8 ratio and
    distance < 300, >= 25 matches, >= 25 inliers of the essential matrix at 1 px, whose rotation is within 10 deg of R_ba"""
    out = [None] * len(cands)
    live = [i for i, (fa, fb, *_ ) in enumerate(cands) if min(len(fa["qdesc"]), len(fb["qdesc"])) >= 25]
    for b0 in range(0, len(live), 96):
        B = live[b0:b0 + 96]; P = len(B)
        Qa = torch.zeros(P, PAD, 128, device=DEV); Tb = torch.zeros(P, PAD, 128, device=DEV)
        na = torch.zeros(P, dtype=torch.long, device=DEV); nb = torch.zeros_like(na)
        for p, i in enumerate(B):
            fa, fb = cands[i][:2]
            Qa[p, :len(fa["qdesc"])] = torch.from_numpy(np.ascontiguousarray(fa["qdesc"], np.float32)).to(DEV)
            Tb[p, :len(fb["qdesc"])] = torch.from_numpy(np.ascontiguousarray(fb["qdesc"], np.float32)).to(DEV)
            na[p], nb[p] = len(fa["qdesc"]), len(fb["qdesc"])
        d2 = (Qa * Qa).sum(-1)[:, :, None] + (Tb * Tb).sum(-1)[:, None] - 2 * Qa @ Tb.transpose(1, 2)
        inf = torch.tensor(float("inf"), device=DEV)
        d2 = torch.where(torch.arange(PAD, device=DEV)[None, None] < nb[:, None, None], d2, inf)
        d2 = torch.where(torch.arange(PAD, device=DEV)[None, :, None] < na[:, None, None], d2, inf)
        v, ix = d2.topk(2, dim=2, largest=False); dd = v.clamp_min(0).sqrt()
        back = d2.argmin(1)                                                        # best a for each b (bf.match(fb, fa))
        mutual = torch.gather(back, 1, ix[..., 0]) == torch.arange(PAD, device=DEV)[None]
        ok = (dd[..., 0] < 0.8 * dd[..., 1]) & (dd[..., 0] < 300) & mutual & (torch.arange(PAD, device=DEV)[None] < na[:, None])
        okc, ixc = ok.cpu().numpy(), ix[..., 0].cpu().numpy()
        M = max(1, int(okc.sum(1).max()))
        xb = np.zeros((P, M, 3)); xa = np.zeros((P, M, 3)); valid = np.zeros((P, M), bool); R0 = np.zeros((P, 3, 3)); f = np.ones(P); mm = []
        for p, i in enumerate(B):
            fa, fb, Ka, Kb, Rba = cands[i]
            ia = np.nonzero(okc[p])[0]; ib = ixc[p, ia]; mm.append(np.c_[ia, ib])
            R0[p], f[p] = Rba, Kb[0, 0]
            if len(ia) < 25:
                continue
            xa[p, :len(ia)] = np.c_[fa["qpts"][ia], np.ones(len(ia))] @ np.linalg.inv(Ka).T
            xb[p, :len(ia)] = np.c_[fb["qpts"][ib], np.ones(len(ia))] @ np.linalg.inv(Kb).T
            valid[p, :len(ia)] = True
        tf = lambda x: torch.tensor(x, dtype=torch.float32, device=DEV)
        inl, R = verify(tf(xb), tf(xa), torch.tensor(valid, device=DEV), tf(R0), f, gen, GATES_LOOP, rot=True)
        inl = inl.cpu().numpy()
        ang = torch.rad2deg(torch.acos(((torch.einsum("pii->p", R @ tf(R0).transpose(1, 2)) - 1) / 2).clamp(-1, 1))).cpu().numpy()
        for p, i in enumerate(B):
            k = np.nonzero(inl[p, :len(mm[p])])[0]
            if len(mm[p]) >= 25 and len(k) >= 25 and ang[p] <= 10:
                out[i] = mm[p][k]
    return out


def match_keyframes(kfs, js, offsets, Ks, Tbc, gen):
    """{j: [(i, c, [(train idx in i, query idx in j), ...])]} for keyframes js, as window_ba's match_kf (offset order, cam 0
    then 1, query order, pairs with >= 15 inliers)"""
    pairs = [(j, j - d, c) for j in js for d in offsets if j - d >= 0 for c in (0, 1)
             if kfs[j]["v"].get(c) is not None and kfs[j - d]["v"].get(c) is not None
             and len(kfs[j]["v"][c]["qdesc"]) >= 20 and len(kfs[j - d]["v"][c]["qdesc"]) >= 20]
    out = {j: [] for j in js}
    for b0 in range(0, len(pairs), 96):
        B = pairs[b0:b0 + 96]; P = len(B)
        Q = torch.zeros(P, PAD, 128, device=DEV); T = torch.zeros(P, PAD, 128, device=DEV)
        nq = torch.zeros(P, dtype=torch.long, device=DEV); nt = torch.zeros_like(nq)
        for p, (j, i, c) in enumerate(B):
            dq, dt = kfs[j]["v"][c]["qdesc"], kfs[i]["v"][c]["qdesc"]
            Q[p, :len(dq)] = torch.from_numpy(np.ascontiguousarray(dq, np.float32)).to(DEV)
            T[p, :len(dt)] = torch.from_numpy(np.ascontiguousarray(dt, np.float32)).to(DEV)
            nq[p], nt[p] = len(dq), len(dt)
        nn, ok = knn_ratio(Q, T, nq, nt)
        okc = ok.cpu().numpy(); nnc = nn.cpu().numpy()
        M = max(1, int(okc.sum(1).max()))
        xi = np.zeros((P, M, 3)); xj = np.zeros((P, M, 3)); valid = np.zeros((P, M), bool); R0 = np.zeros((P, 3, 3)); qidx = []
        for p, (j, i, c) in enumerate(B):
            q = np.nonzero(okc[p])[0]; t = nnc[p, q]; qidx.append((q, t))
            if len(q) < MIN_INL:
                continue
            Ki = np.linalg.inv(Ks[c])
            xj[p, :len(q)] = np.c_[kfs[j]["v"][c]["qpts"][q], np.ones(len(q))] @ Ki.T
            xi[p, :len(q)] = np.c_[kfs[i]["v"][c]["qpts"][t], np.ones(len(q))] @ Ki.T
            valid[p, :len(q)] = True
            Rwi, Rwj = (kfs[i]["T"] @ Tbc[c])[:3, :3], (kfs[j]["T"] @ Tbc[c])[:3, :3]
            R0[p] = Rwi.T @ Rwj                                                    # x_i ~ R_ij x_j
        tf = lambda x: torch.tensor(x, dtype=torch.float32, device=DEV)
        inl = verify(tf(xi), tf(xj), torch.tensor(valid, device=DEV), tf(R0), float(Ks[0][0, 0]), gen).cpu().numpy()
        for p, (j, i, c) in enumerate(B):
            q, t = qidx[p]
            if len(q) < MIN_INL or inl[p].sum() < MIN_INL:
                continue
            k = np.nonzero(inl[p, :len(q)])[0]
            out[j].append((i, c, [(int(t[x]), int(q[x])) for x in k]))
    return out


if __name__ == "__main__":   # self-check: synthetic pairs with known (R, t), 30% inliers, a 0.5 deg rotation prior error
    rng = np.random.default_rng(0); gen = torch.Generator().manual_seed(0); f = 241.6; P, M = 64, 120
    from scipy.spatial.transform import Rotation
    xi = np.zeros((P, M, 3)); xj = np.zeros((P, M, 3)); R0 = np.zeros((P, 3, 3)); truth = np.zeros((P, M), bool)
    for p in range(P):
        R = Rotation.from_rotvec(rng.normal(0, 0.3, 3)).as_matrix(); t = rng.normal(0, 1, 3); t /= np.linalg.norm(t)
        X = np.c_[rng.uniform(-3, 3, (M, 2)), rng.uniform(2, 15, M)]                 # points in camera j
        Xi = X @ R.T + t; a_ = Xi / Xi[:, 2:]; b_ = X / X[:, 2:]
        n_in = int(0.3 * M); out_ = rng.permutation(M)[n_in:]
        a_[out_, :2] += rng.uniform(-0.3, 0.3, (len(out_), 2)); truth[p] = True; truth[p, out_] = False
        a_[:, :2] += rng.normal(0, 0.3 / f, (M, 2)); b_[:, :2] += rng.normal(0, 0.3 / f, (M, 2))
        xi[p], xj[p] = a_, b_; R0[p] = Rotation.from_rotvec(Rotation.from_matrix(R).as_rotvec() + np.radians(0.5) * rng.normal(0, 1, 3) / np.sqrt(3)).as_matrix()
    tf = lambda x: torch.tensor(x, dtype=torch.float32, device=DEV)
    inl = verify(tf(xi), tf(xj), torch.ones(P, M, dtype=torch.bool, device=DEV), tf(R0), f, gen).cpu().numpy()
    import cv2
    cv = np.zeros_like(truth)
    for p in range(P):   # OpenCV's 5-point RANSAC on the same matches, the bar to meet
        _, m = cv2.findEssentialMat(xi[p, :, :2] / xi[p, :, 2:], xj[p, :, :2] / xj[p, :, 2:], np.eye(3), cv2.RANSAC, 0.999, 1.0 / f)
        cv[p] = m.ravel().astype(bool) if m is not None else False
    pr = lambda m: ((m & truth).sum() / truth.sum(), (m & truth).sum() / max(m.sum(), 1))
    (rec, prec), (rc, pc) = pr(inl), pr(cv)
    print(f"selftest over {P} pairs, 30% inliers, 0.5 deg rotation prior error: GPU recall {rec:.3f} precision {prec:.3f}; "
          f"OpenCV 5-point recall {rc:.3f} precision {pc:.3f}")
    assert rec >= rc - 0.02 and prec >= pc - 0.02, "GPU verify below OpenCV on the self-check"
