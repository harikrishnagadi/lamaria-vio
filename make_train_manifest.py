"""Phase A: training manifest from the 23 LaMAria training sequences.

Windows of 8 keyframes (subsample 2, stride 5 — mirroring inference) with pGT
poses interpolated at frame timestamps. Output: one JSON manifest per sequence
listing window image paths + 4x4 GT poses (world_T_body at frame time).
"""
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = "/home/hari/lamaria/data/training"
OUT = "/home/hari/lamaria/ft/manifests"
os.makedirs(OUT, exist_ok=True)

SEQS = [d for d in sorted(os.listdir(ROOT)) if os.path.isfile(f"{ROOT}/{d}/pgt.txt")]
WINDOW, STRIDE_KF, SUBSAMPLE = 8, 5, 2
WINDOW_STEP = 3  # slide windows by 3 keyframes (overlap, more samples)

for seq in SEQS:
    base = f"{ROOT}/{seq}"
    stamps = []
    for line in open(f"{base}/camstamp_cam0.txt"):
        ts, name = line.split()
        stamps.append((float(ts), f"{base}/{seq}/aria/cam0/data/{name}"))
    stamps = stamps[::SUBSAMPLE]
    kf = list(range(0, len(stamps), STRIDE_KF))
    g = np.atleast_2d(np.loadtxt(f"{base}/pgt.txt"))
    if g.shape[0] < 100 or g.shape[1] < 8:
        print(f"{seq}: SKIPPED (pGT has {g.shape[0]} rows — not released for this track)", flush=True)
        continue
    gt_t = g[:, 0] / 1e9
    slerp = Slerp(gt_t, Rotation.from_quat(g[:, 4:8]))
    windows = []
    for w0 in range(0, len(kf) - WINDOW, WINDOW_STEP):
        idxs = kf[w0 : w0 + WINDOW]
        ts_w = [stamps[i][0] for i in idxs]
        if ts_w[0] < gt_t[0] or ts_w[-1] > gt_t[-1]:
            continue
        # require pGT coverage (no >0.5s gap near any frame)
        near = np.searchsorted(gt_t, ts_w)
        if np.any(np.abs(gt_t[np.clip(near, 0, len(gt_t) - 1)] - ts_w) > 0.5):
            continue
        poses = []
        for t in ts_w:
            p = np.array([np.interp(t, gt_t, g[:, k]) for k in (1, 2, 3)])
            R = slerp([t]).as_matrix()[0]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, p
            poses.append(T.tolist())
        windows.append({"paths": [stamps[i][1] for i in idxs], "gt": poses})
    json.dump(windows, open(f"{OUT}/{seq}.json", "w"))
    print(f"{seq}: {len(windows)} windows", flush=True)
print("MANIFEST_DONE")
