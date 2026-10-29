"""Motion router: v4 VIO where it is healthy, the old MASt3R pipeline where v4's velocity runs away.

GT-free. v4 fails by velocity runaway (speed climbs to tens of m/s while the wearer walks at ~1.4 m/s),
so a segment is bad where v4's 1 s speed exceeds --vmax, grown both ways while v4 is clearly faster
than the old pipeline. Inside a bad segment the old trajectory's displacement is used, mapped into
v4's world by a Sim3 fitted on the nearest healthy window; v4 resumes afterwards with a position offset.

usage: python router.py <seq> [--old odo] [--vmax 2.5]
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--v4", default="v4base_fixprep")
ap.add_argument("--old", default="odo", help="old-pipeline variant in runs/old/: odo | ft | fnoise")
ap.add_argument("--vmax", type=float, default=2.5, help="m/s; walking never exceeds this")
ap.add_argument("--ratio", type=float, default=1.5, help="grow a bad segment while v4 > ratio*old + 0.3")
ap.add_argument("--fit_win", type=float, default=60.0, help="s of healthy overlap for the old->v4 Sim3")
ap.add_argument("--runs", default="/Users/hari/paper/lamaria_runs")
ap.add_argument("--tag", default=None)
a = ap.parse_args()


def umeyama(src, dst):
    """s, R, t with dst ~ s R src + t."""
    ms, md = src.mean(0), dst.mean(0)
    S, D = src - ms, dst - md
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    W = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ W @ Vt
    s = (sig * np.diag(W)).sum() / (S ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def speed(t, P):
    """1 s central-difference speed at each sample."""
    lo, hi = np.searchsorted(t, t - 0.5), np.searchsorted(t, t + 0.5).clip(max=len(t) - 1)
    return np.linalg.norm(P[hi] - P[lo], axis=1) / np.maximum(t[hi] - t[lo], 1e-3)


def segments(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))  # [a, b)


def route(t, P, Po, vmax, ratio, fit_win):
    """P: v4 positions, Po: old positions at the same stamps. Returns routed positions and bad mask."""
    sv, so = speed(t, P), speed(t, Po)
    runaway = sv > ratio * so + 0.3
    bad = sv > vmax
    for i0, i1 in segments(bad):  # grow each confirmed failure while v4 still outruns old
        while i0 > 0 and runaway[i0 - 1]:
            i0 -= 1
        while i1 < len(t) and runaway[i1]:
            i1 += 1
        bad[i0:i1] = True
    out, off = P.copy(), np.zeros(3)
    prev_end = 0
    for i0, i1 in segments(bad):
        out[prev_end:i0] = P[prev_end:i0] + off
        # Sim3 old->v4 from the healthy window just before (or just after, if the failure starts early)
        w = (t >= t[i0] - fit_win) & (t < t[i0]) & ~bad
        if t[i0] - t[0] < 10:
            w = (t >= t[i1 - 1]) & (t < t[i1 - 1] + fit_win) & ~bad
        s, R, _ = umeyama(Po[w], P[w]) if w.sum() > 20 else (1.0, np.eye(3), None)
        anchor = out[i0 - 1] if i0 > 0 else P[0]
        out[i0:i1] = anchor + s * (Po[i0:i1] - Po[max(i0 - 1, 0)]) @ R.T
        if i1 < len(t):
            off = out[i1 - 1] + s * R @ (Po[i1] - Po[i1 - 1]) - P[i1]
        prev_end = i1
    out[prev_end:] = P[prev_end:] + off
    return out, bad


def self_check():
    t = np.arange(0, 100, 0.05)
    P = np.c_[1.2 * t, np.zeros_like(t), np.zeros_like(t)]
    out, bad = route(t, P, 0.8 * P, 2.5, 1.5, 60)  # healthy v4, scaled old: untouched
    assert not bad.any() and np.allclose(out, P)
    Pb = P.copy(); m = t > 50
    Pb[m, 0] += 3.0 * (t[m] - 50) ** 2  # constant-acceleration runaway after 50 s
    out, bad = route(t, Pb, 0.8 * P, 2.5, 1.5, 60)
    assert bad[t > 52].all() and np.abs(out - P).max() < 0.2, np.abs(out - P).max()


self_check()
v4 = np.loadtxt(f"{a.runs}/{a.seq}_{a.v4}.tum")
old = np.loadtxt(f"{a.runs}/old/{a.seq}_{a.old}.tum")
t = v4[:, 0]
inside = (t >= old[0, 0]) & (t <= old[-1, 0])
Po = np.stack([np.interp(t, old[:, 0], old[:, k]) for k in (1, 2, 3)], 1)
out, bad = route(t[inside], v4[inside, 1:4], Po[inside], a.vmax, a.ratio, a.fit_win)
res = v4[inside].copy()
res[:, 1:4] = out  # orientation stays v4's: its rotation does not run away, only velocity does
tag = a.tag or f"router_{a.old}"
np.savetxt(f"{a.runs}/{a.seq}_{tag}.tum", res, fmt="%.9f")
dur = t[inside][-1] - t[inside][0]
print(f"{a.seq} {tag}: {len(segments(bad))} bad segments, {bad.mean()*100:.1f}% of {dur:.0f} s routed to {a.old}: "
      + ", ".join(f"{t[inside][i0]-t[0]:.0f}-{t[inside][i1-1]-t[0]:.0f}s" for i0, i1 in segments(bad)))
