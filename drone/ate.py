#!/usr/bin/env python3
"""SE3 and Sim3 ATE (position RMSE, m) of trajectories vs ground truth, matched to the nearest GT sample within 20 ms.
Inputs: TUM (seconds) or our ns-first rows (detected by magnitude). usage: ate.py gt.tum name=traj [name=traj ...]"""
import sys

import numpy as np


def load(f):
    d = np.loadtxt(f)
    return (d[:, 0] / 1e9 if d[0, 0] > 1e12 else d[:, 0]), d[:, 1:4]


def align(A, B, scale):   # B ~ s R A + t (Umeyama)
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean() if scale else 1.0
    return s, R, mb - s * R @ ma


tg, pg = load(sys.argv[1])
for arg in sys.argv[2:]:
    name, f = arg.split("=", 1)
    t, p = load(f)
    i = np.clip(np.searchsorted(tg, t), 1, len(tg) - 1)
    i = np.where(np.abs(tg[i - 1] - t) < np.abs(tg[i] - t), i - 1, i)
    ok = np.abs(tg[i] - t) < float(__import__("os").environ.get("ATE_DT", "0.02"))
    A, B = p[ok], pg[i[ok]]
    out = []
    for scale in (False, True):
        s, R, c = align(A, B, scale)
        out.append(np.sqrt((np.linalg.norm((s * (R @ A.T)).T + c - B, axis=1) ** 2).mean()))
    print(f"{name}: SE3 ATE {out[0]:.3f} m, Sim3 ATE {out[1]:.3f} m (scale {s:.3f}), {ok.sum()} of {len(t)} poses matched")
