#!/usr/bin/env python3
"""4-DoF (yaw + translation, both frames gravity-aligned: OKVIS2, OpenVINS, CUAHN-VIO), SE3 and Sim3 ATE (position RMSE, m) of trajectories vs ground truth, matched to the nearest GT sample within 20 ms.
Inputs: TUM (seconds) or our ns-first rows (detected by magnitude). usage: ate.py gt.tum name=traj [name=traj ...]"""
import sys

import numpy as np


def load(f):
    d = np.loadtxt(f)
    return (d[:, 0] / 1e9 if d[0, 0] > 1e10 else d[:, 0]), d[:, 1:4]   # ns: any time past 10 s; seconds stay below 1e10 (Unix epoch too)


def align(A, B, scale):   # B ~ s R A + t (Umeyama)
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean() if scale else 1.0
    return s, R, mb - s * R @ ma


def align4(A, B):   # B ~ Rz(yaw) A + t
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    y = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]).sum())
    R = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1.0]])
    return 1.0, R, mb - R @ ma


tg, pg = load(sys.argv[1])
for arg in sys.argv[2:]:
    name, f = arg.split("=", 1)
    t, p = load(f)
    i = np.clip(np.searchsorted(tg, t), 1, len(tg) - 1)
    i = np.where(np.abs(tg[i - 1] - t) < np.abs(tg[i] - t), i - 1, i)
    ok = np.abs(tg[i] - t) < float(__import__("os").environ.get("ATE_DT", "0.02"))
    A, B = p[ok], pg[i[ok]]
    out = []
    for s, R, c in (align4(A, B), align(A, B, False), align(A, B, True)):
        out.append(np.sqrt((np.linalg.norm((s * (R @ A.T)).T + c - B, axis=1) ** 2).mean()))
    print(f"{name}: 4DoF ATE {out[0]:.3f} m, SE3 ATE {out[1]:.3f} m, Sim3 ATE {out[2]:.3f} m (scale {s:.3f}), {ok.sum()} of {len(t)} poses matched")
