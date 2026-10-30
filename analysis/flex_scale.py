"""Diagnosis only (uses GT): does Basalt's local scale error grow with scene depth, as an unmodelled stereo toe-in
(flexing glasses) predicts? Per 30 s segment: excess = 1/s - 1 (s = Sim3 scale est->GT; > 0 means the map is too large)
vs median landmark depth from our global pass. Toe-in model: excess ~= (delta / B) * Z, delta in rad, B = baseline.

usage: python flex_scale.py <scratch dir> <tag>:<seq> ...
"""
import sys
import numpy as np

B = 0.1376   # stereo baseline (m), calib_cam*.yaml


def load(p):
    d = np.loadtxt(p)
    return d[:, 0], d[:, 1:4]


def umeyama_scale(src, dst):
    S, D = src - src.mean(0), dst - dst.mean(0)
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    W = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return (sig * np.diag(W)).sum() / (S ** 2).sum(1).mean()


def segments(sd, r, q, seg=30.0, min_span=8.0):
    tg, pg = load(f"/Users/hari/paper/lamaria_runs/{q}_gt.tum")
    te, pe = load(f"{sd}/bzr_{r}.txt.tum")
    k = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1)
    k -= (te - tg[k - 1]) < (tg[k] - te)
    ok = np.abs(tg[k] - te) < 0.1
    te, pe, k = te[ok], pe[ok], k[ok]
    st = np.load(f"{sd}/f3p_bzr{r}.txt.states.npz")
    lm = np.load(f"{sd}/f3p_bzr{r}.txt.lms.npz")
    kf = lm["obs"][:, 0].astype(int)
    depth = np.linalg.norm(lm["X"] - st["T"][kf, :3, 3], axis=1)
    out = []
    for a in np.arange(te[0], te[-1] - seg, seg):
        m = (te >= a) & (te < a + seg)
        g = pg[k[m]]
        if m.sum() < 50 or np.linalg.norm(g.max(0) - g.min(0)) < min_span:
            continue   # standing still: scale is undefined
        km = np.where((st["t"] >= a) & (st["t"] < a + seg))[0]
        dm = depth[np.isin(kf, km)]
        if len(dm) < 100:
            continue
        out.append((1 / umeyama_scale(pe[m], g) - 1, np.median(dm)))
    return np.array(out)


def fit(a):
    A = np.c_[a[:, 1], np.ones(len(a))]
    (sl, ic), *_ = np.linalg.lstsq(A, a[:, 0], rcond=None)
    return sl, ic, np.corrcoef(a[:, 0], a[:, 1])[0, 1]


sd = sys.argv[1]
dev = {}
print("walk          n  excess%  depth_m   slope%/m  icpt%    r    toe-in deg (slope*B)")
for p in sys.argv[2:]:
    r, q = p.split(":")
    a = segments(sd, r, q)
    sl, ic, rr = fit(a)
    d = "B" if q[:4] in ("R_08", "R_09", "R_10") else "A"
    dev.setdefault(d, []).append(a)
    print(f"{q:12s} {len(a):3d}  {100 * a[:, 0].mean():+6.2f}  {np.median(a[:, 1]):6.1f}   {100 * sl:+7.3f}  {100 * ic:+6.2f}  {rr:+.2f}  {np.degrees(sl * B):+.4f}")
for d, l in sorted(dev.items()):
    a = np.vstack(l)
    sl, ic, rr = fit(a)
    # through the origin: the pure toe-in model has no intercept
    s0 = (a[:, 0] @ a[:, 1]) / (a[:, 1] @ a[:, 1])
    res = a[:, 0] - s0 * a[:, 1]
    print(f"device {d}: n {len(a)} slope {100 * sl:+.3f}%/m icpt {100 * ic:+.2f}% r {rr:+.2f} | origin fit {100 * s0:+.3f}%/m "
          f"(toe-in {np.degrees(s0 * B):+.4f} deg), excess std {100 * a[:, 0].std():.2f}% -> residual {100 * res.std():.2f}%")
