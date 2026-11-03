#!/usr/bin/env python3
"""drift_dissect.py name:est.txt:knots.npz:window_ba.log:device ...: where the final output's local scale and heading
errors (oracle.py's 30 s windows vs GT; diagnosis only) happen, against GT-free properties of the same 30 s of walk:
speed, standing still, turning, height change, straightness (from est), and online toe-in, loop edges added, landmarks
per keyframe (window_ba log). One row per 30 s (windows don't overlap, so rows are close to independent)."""
import re
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

rows = []
for arg in sys.argv[1:]:
    name, est, kn, log, dev = arg.split(":")
    E = np.loadtxt(est); t = E[:, 0] / 1e9; p = E[:, 1:4]; R = Rotation.from_quat(E[:, 4:8])
    K = np.load(kn); knots, sc, yw = K["knots"], K["scale"], K["yaw"]
    W = [(float(m[1]), int(m[2]), int(m[3]), int(m[4]), float(m[5]) if m[5] != "None" else np.nan)
         for m in re.finditer(r"window \d+ t=(\d+)s kfs (\d+) lm (\d+) .*?loops \+(\d+) \(\d+\) toe (\S+)", open(log, errors="ignore").read())]
    W = np.array(W)   # walk time (s from the first keyframe), keyframes, landmarks, loops added, toe deg
    g = np.arange(t[0], t[-1], 1.0)   # 1 s grid
    i = np.searchsorted(t, g).clip(max=len(t) - 1)
    pg, Rg = p[i], R[i]
    step = np.linalg.norm(np.diff(pg, axis=0), axis=1)
    turn = np.abs(np.degrees((Rg[1:] * Rg[:-1].inv()).as_rotvec()[:, 2]))   # turn about world z, deg per s
    dz = np.abs(np.diff(pg[:, 2]))
    for k in knots[3::6]:   # window centres 30 s apart (knots are 5 s apart, windows +-15 s)
        w = (g[:-1] >= k - 15) & (g[:-1] < k + 15)
        if w.sum() < 25:
            continue
        hd = np.degrees(np.interp(k + 15, knots, yw) - np.interp(k - 15, knots, yw))
        lw = W[(W[:, 0] + t[0] >= k - 15) & (W[:, 0] + t[0] < k + 15)]
        rows.append(dict(walk=name, dev=dev, t=k - t[0], scale_err=np.interp(k, knots, sc) - 1, heading=hd,
                         speed=step[w].mean(), still=(step[w] < 0.15).mean(), turn=turn[w].mean(), climb=dz[w].mean(),
                         straight=np.linalg.norm(pg[:-1][w][-1] - pg[:-1][w][0]) / max(step[w].sum(), 1e-6),
                         toe=np.nanmean(np.abs(lw[:, 4])) if len(lw) else np.nan, loops=lw[:, 3].sum() if len(lw) else 0,
                         lm_kf=(lw[:, 2] / lw[:, 1]).mean() if len(lw) else np.nan))

cols = ["speed", "still", "turn", "climb", "straight", "toe", "loops", "lm_kf"]
X = {c: np.array([r[c] for r in rows]) for c in cols + ["scale_err", "heading"]}
walks = sorted({r["walk"] for r in rows})
print(f"{len(rows)} windows of 30 s from {len(walks)} walks\n")
print("walk    dev  |scale err| median/p90   |heading| deg per 30 s median/p90")
for wk in walks:
    s = np.array([abs(r["scale_err"]) for r in rows if r["walk"] == wk]); h = np.array([abs(r["heading"]) for r in rows if r["walk"] == wk])
    print(f"{wk:7s} {[r['dev'] for r in rows if r['walk'] == wk][0]:3s}  {np.median(s):.3f} / {np.percentile(s, 90):.3f}            {np.median(h):.2f} / {np.percentile(h, 90):.2f}")
for dev in ("A", "B"):
    m = np.array([r["dev"] == dev for r in rows])
    if m.any():
        print(f"device {dev}: |scale err| median {np.median(np.abs(X['scale_err'][m])):.3f}, |heading| median {np.median(np.abs(X['heading'][m])):.2f} deg, {m.sum()} windows")

print("\nSpearman rho (p) over all windows   |scale err|      signed scale err   |heading|")
for c in cols:
    v = ~np.isnan(X[c])
    out = [spearmanr(X[c][v], y[v]) for y in (np.abs(X["scale_err"]), X["scale_err"], np.abs(X["heading"]))]
    print(f"  {c:9s} " + "   ".join(f"{o.statistic:+.2f} ({o.pvalue:.3f})" for o in out))

print("\nworst 10 windows by |scale err| and by |heading|:")
for key in ("scale_err", "heading"):
    for r in sorted(rows, key=lambda r: -abs(r[key]))[:10]:
        print(f"  {key:9s} {r['walk']} t={r['t']:4.0f}s scale_err {r['scale_err']:+.3f} heading {r['heading']:+.2f} deg | speed {r['speed']:.2f} still {r['still']:.2f} "
              f"turn {r['turn']:.1f} climb {r['climb']:.3f} straight {r['straight']:.2f} toe {r['toe']:.2f} loops {r['loops']:.0f} lm/kf {r['lm_kf']:.0f}")
