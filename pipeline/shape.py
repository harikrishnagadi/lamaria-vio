"""Error shape of one estimate vs GT (diagnosis only): Sim3 scale, error over time, heading/vertical drift, 30 s RPE.

usage: python shape.py <gt.tum> <est.tum> [more est.tum ...]
"""
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def load(p):
    d = np.loadtxt(p)
    return d[:, 0], d[:, 1:4], Rotation.from_quat(d[:, 4:8])


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    S, D = src - ms, dst - md
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    W = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ W @ Vt
    s = (sig * np.diag(W)).sum() / (S ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


tg, pg, Rg = load(sys.argv[1])
for f in sys.argv[2:]:
    te, pe, Re = load(f)
    k = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1)
    k -= (te - tg[k - 1]) < (tg[k] - te)
    ok = np.abs(tg[k] - te) < 0.1
    te, pe, Re, k = te[ok], pe[ok], Re[ok], k[ok]
    s, R, t = umeyama(pe, pg[k])
    pa = s * pe @ R.T + t
    err = pa - pg[k]
    t0 = te - te[0]
    print(f"\n{f.split('/')[-1]}: {t0[-1]:.0f} s, path {np.linalg.norm(np.diff(pg[k], axis=0), axis=1).sum():.0f} m, "
          f"Sim3 ATE {np.sqrt((err ** 2).sum(1).mean()):.3f}, scale {s:.4f}")
    # heading of the aligned estimate vs GT (yaw about the GT up axis, assumed z)
    Ra = Rotation.from_matrix(R) * Re
    dyaw = np.degrees(np.unwrap(np.radians((Ra * Rg[k].inv()).as_euler("zyx", degrees=True)[:, 0]), period=2 * np.pi))
    bins = np.linspace(0, len(te), 11).astype(int)
    print("  decile   |err| m   horiz   vert   yaw deg")
    for a_, b_ in zip(bins[:-1], bins[1:]):
        e = err[a_:b_]
        print(f"  {t0[a_]:6.0f}s  {np.linalg.norm(e, axis=1).mean():6.3f}  {np.linalg.norm(e[:, :2], axis=1).mean():6.3f}"
              f"  {e[:, 2].mean():+6.3f}  {dyaw[a_:b_].mean():+6.2f}")
    # 30 s relative error: translation as % of distance, heading change error
    j = np.searchsorted(te, te + 30)
    m = j < len(te)
    i, j = np.nonzero(m)[0][::20], j[m][::20]
    de = np.linalg.norm(pe[j] - pe[i], axis=1) * s
    dg = np.linalg.norm(pg[k[j]] - pg[k[i]], axis=1)
    rel_e = (Re[i].inv() * Re[j])
    rel_g = (Rg[k[i]].inv() * Rg[k[j]])
    rot = np.degrees((rel_e * rel_g.inv()).magnitude())
    keep = dg > 5
    print(f"  30 s windows: length ratio median {np.median(de[keep] / dg[keep]):.4f} "
          f"(p10 {np.percentile(de[keep] / dg[keep], 10):.4f}, p90 {np.percentile(de[keep] / dg[keep], 90):.4f}); "
          f"rotation error median {np.median(rot):.2f} deg, p90 {np.percentile(rot, 90):.2f}")
