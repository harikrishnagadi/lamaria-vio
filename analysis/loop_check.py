#!/usr/bin/env python3
"""loop_check.py gt.tum run.txt.states.npz: each online loop edge (window_ba lc_k / lc_T: k2's body in k3's) against the
GT relative pose at the two keyframe times (diagnosis, GT walks only). The GT body frame may differ from ours (the CP
walks' pgt: 105 deg); it is estimated from the run's keyframe rotations and removed, so the full 6-DoF error is compared.
Also a GT-free check to test: each edge's implied drift (its pose against the run's own estimate of the same pair) vs
the median of the edges between the same two places (both ends within --near keyframes)."""
import sys

import numpy as np
from scipy.spatial.transform import Rotation

NEAR = 10
d = np.loadtxt(sys.argv[1])
tg = d[:, 0] / 1e9 if d[0, 0] > 1e10 else d[:, 0]
s = np.load(sys.argv[2])
kt, K, T, Te = s["t"], s["lc_k"], s["lc_T"], s["T"]
if not len(K):
    sys.exit("no loop edges")


def gt(t):   # interpolated between the GT poses either side (the CP walks' GT is sparse); gap = their time apart
    i = int(np.clip(np.searchsorted(tg, t), 1, len(tg) - 1))
    w = np.clip((t - tg[i - 1]) / (tg[i] - tg[i - 1]), 0, 1)
    M = np.eye(4); M[:3, 3] = (1 - w) * d[i - 1, 1:4] + w * d[i, 1:4]
    M[:3, :3] = (Rotation.from_quat(d[i - 1, 4:8]) * Rotation.from_rotvec(w * (Rotation.from_quat(d[i - 1, 4:8]).inv() * Rotation.from_quat(d[i, 4:8])).as_rotvec())).as_matrix()
    return M, tg[i] - tg[i - 1] if tg[i - 1] <= t <= tg[i] else np.inf


inv = np.linalg.inv
G = {k: gt(kt[k]) for k in np.unique(K)}
ks = [k for k in G if G[k][1] <= 0.25]
P, Q = np.array([G[k][0][:3, 3] for k in ks]), np.array([Te[k][:3, 3] for k in ks])
U, _, Vt = np.linalg.svd((P - P.mean(0)).T @ (Q - Q.mean(0)))
W = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt   # our world -> GT world (rotation of the position fit)
X = Rotation.from_matrix([(W @ Te[k][:3, :3]).T @ G[k][0][:3, :3] for k in ks]).mean().as_matrix()   # GT body in ours
X = np.eye(3) if np.degrees(np.linalg.norm(Rotation.from_matrix(X).as_rotvec())) < 10 else X
ang = lambda M: np.degrees(np.linalg.norm(Rotation.from_matrix(M[:3, :3]).as_rotvec()))
dev = np.array([inv(inv(Te[k3]) @ Te[k2]) @ rel for (k3, k2), rel in zip(K, T)])   # edge vs the run's estimate
rows = []
for i, ((k3, k2), rel) in enumerate(zip(K, T)):
    (G3, e3), (G2, e2) = G[k3], G[k2]
    if max(e3, e2) > 0.25:
        continue
    Rg = inv(G3) @ G2
    Rg[:3, :3] = X @ Rg[:3, :3] @ X.T; Rg[:3, 3] = X @ Rg[:3, 3]   # GT relative pose in our body frame (lever arm ignored)
    err = inv(Rg) @ rel
    nb = [j for j, (a3, a2) in enumerate(K) if j != i and abs(a3 - k3) <= NEAR and abs(a2 - k2) <= NEAR] + \
         [j for j, (a3, a2) in enumerate(K) if abs(a2 - k3) <= NEAR and abs(a3 - k2) <= NEAR]   # reverse edges too
    nb_t = [dev[j][:3, 3] if abs(K[j][0] - k3) <= NEAR else inv(dev[j])[:3, 3] for j in nb]
    cons = np.linalg.norm(dev[i][:3, 3] - np.median(nb_t, 0)) if len(nb_t) >= 2 else np.nan
    rows.append((k3, k2, kt[k2] - kt[k3], np.linalg.norm(rel[:3, 3]), ang(err), np.linalg.norm(err[:3, 3]),
                 np.linalg.norm(dev[i][:3, 3]), cons, len(nb)))
r = np.array(rows)
print(f"{len(r)} edges with GT: rotation error median {np.median(r[:, 4]):.2f} deg, translation error median {np.median(r[:, 5]):.3f} m "
      f"(p90 {np.percentile(r[:, 5], 90):.3f}); edge length median {np.median(r[:, 3]):.2f} m")
for lim_r, lim_t in ((2, 0.3), (5, 1.0)):
    bad = (r[:, 4] > lim_r) | (r[:, 5] > lim_t)
    print(f"  off by > {lim_r} deg or > {lim_t} m: {bad.sum()}")
from scipy.stats import spearmanr
rho = spearmanr(r[:, 3], r[:, 5])
print(f"translation error vs edge length: Spearman {rho.statistic:+.2f} (p {rho.pvalue:.3f}); error / length median {np.median(r[:, 5] / np.maximum(r[:, 3], 0.05)):.3f}")
for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 30)):
    b = (r[:, 3] >= lo) & (r[:, 3] < hi)
    if b.any():
        print(f"  edges {lo}-{hi} m: {b.sum():3d}, translation error median {np.median(r[b, 5]):.3f} m, rotation {np.median(r[b, 4]):.2f} deg")
bad = r[:, 5] > 0.2
v = ~np.isnan(r[:, 7])
print(f"GT-free signals for the {bad.sum()} edges off by > 0.2 m vs the {(~bad).sum()} others (median):")
print(f"  edge length            {np.median(r[bad, 3]):.2f} vs {np.median(r[~bad, 3]):.2f} m")
print(f"  drift vs own estimate  {np.median(r[bad, 6]):.3f} vs {np.median(r[~bad, 6]):.3f} m")
print(f"  disagreement w/ nbrs   {np.nanmedian(r[bad & v, 7]):.3f} vs {np.nanmedian(r[~bad & v, 7]):.3f} m ({(bad & v).sum()} / {(~bad & v).sum()} edges with >= 2 neighbours)")
for k3, k2, dt, ln, er, et, dv, cs, nn in r[np.argsort(-r[:, 5])][:8]:
    print(f"  kf {int(k3)}-{int(k2)} ({dt:.0f} s apart, {ln:.2f} m): off {er:.2f} deg / {et:.3f} m | drift {dv:.3f} m, vs {int(nn)} nbrs {cs:.3f} m")
