"""Leave-one-walk-out trust policy: fit log(error) ~ log(features) (ridge) on every walk but <seq>, predict <seq>'s
per-keyframe v4 step error, and write it for window_ba.py --odo_trust (no GT of <seq> is used).
usage: python trust_predict.py trust.npz R_04_medium --out <run>.trust.npz
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("seq")
ap.add_argument("--out", required=True)
ap.add_argument("--lam", type=float, default=1.0)
a = ap.parse_args()
d = np.load(a.data)
X = np.log1p(np.abs(d["X"]))
tr, te = (d["seq"] != a.seq) & ~np.isnan(d["Y"][:, 0]), d["seq"] == a.seq
assert te.any(), f"{a.seq} has no rows in {a.data}"
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
Z = np.column_stack([(X - mu) / sd, np.ones(len(X))])
pred = {}
for j, name in [(0, "trans_m"), (1, "rot_deg")]:
    w = np.linalg.solve(Z[tr].T @ Z[tr] + a.lam * np.eye(Z.shape[1]), Z[tr].T @ np.log(d["Y"][tr, j]))
    pred[name] = np.exp(Z[te] @ w)
np.savez(a.out, k=d["k"][te], **pred)
print(f"{a.seq}: trained on {tr.sum()} keyframes of other walks; predicted step error median "
      f"{np.median(pred['trans_m']) * 1e3:.1f} mm ({np.percentile(pred['trans_m'], 10) * 1e3:.1f}-"
      f"{np.percentile(pred['trans_m'], 90) * 1e3:.1f}), {np.median(pred['rot_deg']):.3f} deg")
