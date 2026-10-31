# per-segment local Sim3 scale and global-Sim3 error vs pseudo-GT (diagnosis only); usage: segscale.py gt.tum a.tum [b.tum ...]
import sys, numpy as np
def load(f): d = np.loadtxt(f); return d[:, 0], d[:, 1:4]
def sim3(A, B):  # B ~ s R A + t
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean(); return s, R, mb - s * R @ ma
tg, pg = load(sys.argv[1]); SEG = 30
for f in sys.argv[2:]:
    t, p = load(f); i = np.clip(np.searchsorted(tg, t), 1, len(tg) - 1); i = np.where(np.abs(tg[i - 1] - t) < np.abs(tg[i] - t), i - 1, i)
    ok = np.abs(tg[i] - t) < 0.1; t, p, g = t[ok], p[ok], pg[i[ok]]
    s, R, c = sim3(p, g); e = np.linalg.norm((s * (R @ p.T)).T + c - g, axis=1)
    print(f"{f}: global s {s:.3f} ATE {np.sqrt((e**2).mean()):.3f}")
    k = ((t - t[0]) // SEG).astype(int); rows = []
    for j in range(k.max() + 1):
        m = k == j
        if m.sum() < 50: continue
        sl, *_ = sim3(p[m], g[m]); L = np.linalg.norm(np.diff(g[m], axis=0), axis=1).sum()
        rows.append(f"{j*SEG:4d}s s{sl:.3f} e{np.sqrt((e[m]**2).mean()):.2f} L{L:4.0f}")
    for r in range(0, len(rows), 4): print("   " + " | ".join(rows[r:r + 4]))
