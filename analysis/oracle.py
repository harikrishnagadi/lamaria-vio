#!/usr/bin/env python3
"""oracle.py est.txt gt.tum out_prefix [fraction ...]: GT-corrected copies of a trajectory (diagnosis only, GT walks): which error
component costs the score. est in submission format (ns, world_from_imu, qx qy qz qw); gt TUM (s). Writes
<out_prefix>_<variant>.txt in the same format, at est's own timestamps:
  gt         GT interpolated at est's times (ceiling: what the evaluator gives a perfect trajectory at our rate)
  resetN     est re-anchored to GT every N s: keeps only error that builds up within N s (perfect long-term drift)
  scale      est increments rescaled to GT path length (30 s windows): perfect local scale, heading drift kept
  yaw        est rotations and increments turned by GT's heading drift (30 s windows): perfect heading, scale kept
  scaleyaw   both
est is first Sim3-aligned to GT (the evaluator realigns on control points anyway)."""
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

E = np.loadtxt(sys.argv[1]); G = np.loadtxt(sys.argv[2]); out = sys.argv[3]
te = E[:, 0] / 1e9
tg = G[:, 0] / 1e9 if G[0, 0] > 1e10 else G[:, 0]
pe, Re = E[:, 1:4], Rotation.from_quat(E[:, 4:8])
pg, Rg = G[:, 1:4], Rotation.from_quat(G[:, 4:8])


def at(t, ts, p, R):   # poses interpolated at times t (inside ts)
    return np.stack([np.interp(t, ts, p[:, i]) for i in range(3)], 1), Slerp(ts, R)(t)


m = (tg >= te[0]) & (tg <= te[-1])   # GT samples inside est's span
ts = tg[m]
pe_s, Re_s = at(ts, te, pe, Re)
P, Q = pg[m], pe_s
mp, mq = P.mean(0), Q.mean(0)
U, S, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
A = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / ((Q - mq) ** 2).sum()
pe = s * (pe - mq) @ A.T + mp
Re = Rotation.from_matrix(A) * Re
pe_s, Re_s = at(ts, te, pe, Re)
# the pseudo-GT's body frame is not our IMU's: GT rotations into our body frame (after the world alignment)
X = (Re_s.inv() * Rg[m]).mean()
Xs = np.degrees((Re_s.inv() * Rg[m] * X.inv()).magnitude())
print(f"GT body frame vs ours: {np.degrees(X.magnitude()):.1f} deg, spread median {np.median(Xs):.2f} / p95 {np.percentile(Xs, 95):.2f} deg")
lever = np.zeros(3)
if np.degrees(X.magnitude()) > 10:   # a GT in another body frame (the CP walks' pgt); in ours the fit would only soak up our error
    Rg = Rg * X.inv()
    lever = np.linalg.lstsq(Rg[m].as_matrix().reshape(-1, 3), (pe_s - pg[m]).ravel(), rcond=None)[0]
pg = pg + Rg.apply(lever)   # GT positions moved to our IMU origin
Rg_s = Rg[m]
print(f"lever arm GT body -> our IMU {lever.round(3)} m")
print(f"Sim3 to GT: scale {s:.4f}, ATE {np.sqrt(((pe_s - pg[m]) ** 2).sum(1).mean()):.3f} m over {len(ts)} GT samples")


def write(name, p, R, keep=None):
    keep = np.ones(len(te), bool) if keep is None else keep
    np.savetxt(f"{out}_{name}.txt", np.c_[E[keep, 0].astype(np.int64), p[keep], R[keep].as_quat()],
               fmt=["%d"] + ["%.6f"] * 3 + ["%.9f"] * 4)


# gt: only where GT has no gap over 1.05 s (est times outside GT coverage keep est's pose re-anchored to the last GT)
i = np.clip(np.searchsorted(tg, te) - 1, 0, len(tg) - 2)
ok = (te >= tg[0]) & (te <= tg[-1]) & (tg[i + 1] - tg[i] <= 1.05)
pgi, Rgi = at(np.clip(te, tg[0], tg[-1]), tg, pg, Rg)
write("gt", pgi, Rgi, ok)


def reset(N):   # each N s piece: est's motion since the piece's first GT sample, put on that GT pose
    p, R = pe.copy(), Re
    Rl = Re.as_matrix().copy()
    for k0 in np.arange(ts[0], te[-1], N):
        sel = (te >= k0) & (te < k0 + N)
        j = np.searchsorted(ts, k0)
        if j >= len(ts) or not sel.any():
            continue
        Ta = Rg_s[j] * Re_s[j].inv()   # rotation est -> GT at the anchor
        p[sel] = pg[m][j] + Ta.apply(pe[sel] - pe_s[j])
        Rl[sel] = (Ta * Re[sel]).as_matrix()
    return p, Rotation.from_matrix(Rl)


for N in (240, 120, 60, 30, 10):
    write(f"reset{N}", *reset(N))

# local corrections at knots every 5 s from 30 s windows of consecutive GT pairs (both < 1.05 s apart)
# 2 s chords, not consecutive samples: GT jitter would inflate a path length; scale = least squares of chord vectors
j = np.searchsorted(ts, ts + 2.0).clip(max=len(ts) - 1)
dg = pg[m][j] - pg[m]; de = pe_s[j] - pe_s; tm = (ts[j] + ts) / 2
good = np.abs(ts[j] - ts - 2.0) < 0.3
knots = np.arange(ts[0], ts[-1] + 5, 5)
sc, yw = [], []
yaw_drift = (Rg_s * Re_s.inv()).as_euler("zyx")[:, 0]   # heading of GT relative to est, per GT sample
for k in knots:
    w = good & (np.abs(tm - k) < 15)
    ee = (de[w] ** 2).sum()
    sc.append((dg[w] * de[w]).sum() / ee if ee > 0.5 else 1.0)
    v = np.abs(ts - k) < 15
    yw.append(np.angle(np.exp(1j * yaw_drift[v]).mean()) if v.any() else np.nan)
sc, yw = np.array(sc), np.array(yw)
yw = np.unwrap(np.interp(knots, knots[~np.isnan(yw)], yw[~np.isnan(yw)]))   # knots without GT: neighbours' value
s_t = np.interp(te, knots, sc); y_t = np.interp(te, knots, yw)
np.savez(f"{out}_knots.npz", knots=knots, scale=sc, yaw=yw)   # per-window scale and heading error (drift_dissect.py)


def integrate(use_s, use_y):   # fractions of the scale and heading corrections (1: full, 0: none)
    d = np.diff(pe, axis=0) * s_t[1:, None] ** use_s
    Rz = Rotation.from_euler("z", use_y * y_t[:, None])
    d = Rz[1:].apply(d)
    p = np.vstack([pe[:1], pe[0] + np.cumsum(d, 0)])
    return p, (Rz * Re if use_y else Re)


print(f"oracle scale range {sc.min():.3f}-{sc.max():.3f}, heading drift range {np.degrees(np.ptp(yw)):.1f} deg")
for name, a, b in (("scale", 1, 0), ("yaw", 0, 1), ("scaleyaw", 1, 1)):
    write(name, *integrate(a, b))
for f in map(float, sys.argv[4:]):   # partial oracles: fraction f of both corrections (f*100 in the name)
    write(f"both{f * 100:.0f}", *integrate(f, f)); write(f"scale{f * 100:.0f}", *integrate(f, 0)); write(f"yaw{f * 100:.0f}", *integrate(0, f))
