"""Forensic review of 'failed' sequences: is the RMSE verdict real, or an
artifact (init transient / spike / coverage gap / axis pathology)?"""
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def umeyama_sim3(X, Y):
    """align X->Y with scale; returns aligned X."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    S = Yc.T @ Xc / len(X)
    U, D, Vt = np.linalg.svd(S)
    sgn = np.sign(np.linalg.det(U @ Vt))
    E = np.diag([1, 1, sgn])
    R = U @ E @ Vt
    s = np.trace(np.diag(D) @ E) / (Xc ** 2).sum() * len(X)
    return (s * (R @ Xc.T)).T + my


def load(f):
    d = np.loadtxt(f)
    ts = d[:, 0] / 1e9 if d[0, 0] > 1e7 else d[:, 0]
    return ts, d[:, 1:4]


seq, est_f = sys.argv[1], sys.argv[2]
gt_f = f"/home/hari/lamaria/data/training/{seq}/pgt.txt"
tg, pg = load(gt_f)
te, pe = load(est_f)
# associate
idx = np.searchsorted(tg, te)
idx = np.clip(idx, 0, len(tg) - 1)
ok = np.abs(tg[idx] - te) < 0.1
cov_est = ok.mean()
gt_span = (te[ok].max() - te[ok].min()) / max(tg[-1] - tg[0], 1e-9)
A = umeyama_sim3(pe[ok], pg[idx[ok]])
err = np.linalg.norm(A - pg[idx[ok]], axis=1)
n = len(err)
tenth = max(n // 10, 1)
rmse = float(np.sqrt((err ** 2).mean()))
seg_rmse = [float(np.sqrt((err[i * n // 5:(i + 1) * n // 5] ** 2).mean())) for i in range(5)]
eg = pg[idx[ok]].max(0) - pg[idx[ok]].min(0)
ee = A.max(0) - A.min(0)
print(f"{seq}: rmse={rmse:.2f} median={np.median(err):.2f} p90={np.percentile(err,90):.2f} max={err.max():.2f}")
print(f"   first10%={np.sqrt((err[:tenth]**2).mean()):.2f} last10%={np.sqrt((err[-tenth:]**2).mean()):.2f} "
      f"5seg_rmse={[round(x,1) for x in seg_rmse]}")
print(f"   coverage: {cov_est*100:.0f}% of est matched, spans {gt_span*100:.0f}% of gt; "
      f"extent ratio est/gt: {np.round(ee/np.maximum(eg,1e-6),2)}")
verdict = "UNIFORM-DRIFT" if np.median(err) > 0.5 * rmse else ("SPIKE/TRANSIENT-DOMINATED" if err.max() > 3 * np.median(err) else "MIXED")
print(f"   VERDICT: {verdict}")
