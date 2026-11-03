#!/usr/bin/env python3
"""sift_refine.py <run> <seq> <edges cache>: Basalt-style patch alignment of window_ba's SIFT keypoints. SIFT's DoG
position is re-detected in every image (no drift, ~0.3-0.5 px noise); here each keypoint is instead aligned (pyramidal
Lucas-Kanade, the frame-to-frame alignment Basalt tracks with) to its closest older match at that match's own refined
position, in keyframe order, so only past images are used (causal) and tracks chain as Basalt's do. (Aligning to the
track's oldest view instead passed 13-22%: LK passes 58% of matches 1 keyframe apart, under 12% at 12 and more.) A
refined position is kept only if it stays within --max_px of the SIFT one and LK from it back returns within --fb_px
(forward-backward check); else the next closest match is tried (--tries), then the SIFT position stays. Writes <run>.sift<N>c<C>.pkl.lk.pkl: per
keyframe {cam: refined qpts}; window_ba --lk reads it in place of the SIFT positions. Same matches, same tracks."""
import argparse
import pickle
import time
from collections import OrderedDict

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("seq")
ap.add_argument("edges", help="window_ba's --causal match cache (<run>.sift...edges.r.pkl): [(i, c, pairs)] per keyframe")
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
ap.add_argument("--sift", type=int, default=1500)
ap.add_argument("--contrast", type=float, default=0.01)
ap.add_argument("--win", type=int, default=15, help="LK patch size (px)")
ap.add_argument("--max_px", type=float, default=1.5, help="keep a refined position at most this far from SIFT's")
ap.add_argument("--tries", type=int, default=3, help="older matches tried per view, closest first")
ap.add_argument("--fb_px", type=float, default=0.3, help="forward-backward check: back-tracked point within this of the reference")
a = ap.parse_args()

kfs = pickle.load(open(a.run + ".loopdb.pkl", "rb"))["kfs"]
fcache = a.run + f".sift{a.sift}c{a.contrast}.pkl"
feats = pickle.load(open(fcache, "rb"))
edges, _ = pickle.load(open(a.edges, "rb"))
base = f"{a.data_root}/{a.seq}"
names = {c: np.loadtxt(f"{base}/camstamp_cam{c}.txt", dtype=str)[10:] for c in (0, 1)}   # window_ba's frame list
imgs = OrderedDict()


def img(k, c):   # LRU: references reach back up to the oldest offset (256 keyframes)
    if (k, c) not in imgs:
        assert abs(float(names[c][kfs[k]["i"], 0]) - kfs[k]["t"]) < 0.02, "keyframe index does not match the image list"
        im = cv2.imread(f"{base}/{a.seq}/aria/cam{c}/data/{names[c][kfs[k]['i'], 1]}", cv2.IMREAD_GRAYSCALE)
        # the rectified cameras differ by a few px and LK needs one size: pad right/bottom (coordinates unchanged)
        imgs[k, c] = cv2.copyMakeBorder(im, 0, 600 - im.shape[0], 0, 800 - im.shape[1], cv2.BORDER_REPLICATE)
        if len(imgs) > 1200:
            imgs.popitem(last=False)
    imgs.move_to_end((k, c))
    return imgs[k, c]


LK = dict(winSize=(a.win, a.win), maxLevel=1, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
out = [{c: f[c]["qpts"].copy() for c in (0, 1)} for f in feats]
t0 = time.time(); n_try = n_ok = 0
for j in range(len(kfs)):
    # each view of keyframe j: its older matches, closest first (cam0 of the same keyframe, for stereo, last)
    cand = {}
    for i, c, pairs in edges[j]:
        for fi, fj in pairs:
            if c < 0:
                cand.setdefault((1, fj), []).append((np.inf, j, 0, fi))
            else:
                cand.setdefault((c, fj), []).append((j - i, i, c, fi))
    left = {v: sorted(cs)[:a.tries] for v, cs in cand.items()}
    for _ in range(a.tries):   # a view whose alignment fails tries its next closest match
        jobs = {}
        for (cq, fq), cs in left.items():
            if cs:
                _, kr, cr, fr = cs.pop(0)
                jobs.setdefault((kr, cr, cq), []).append((fr, fq))
        if not jobs:
            break
        for (kr, cr, cq), fl in jobs.items():
            fr, fq = np.array(fl).T
            P0 = out[kr][cr][fr].reshape(-1, 1, 2).astype(np.float32)   # the match's own refined position: chained as Basalt's tracks
            P1 = feats[j][cq]["qpts"][fq].reshape(-1, 1, 2).astype(np.float32)
            P1r, st, _ = cv2.calcOpticalFlowPyrLK(img(kr, cr), img(j, cq), P0, P1.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
            P0b, st2, _ = cv2.calcOpticalFlowPyrLK(img(j, cq), img(kr, cr), P1r, P0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(P1r - P1, axis=2).ravel() < a.max_px) \
                & (np.linalg.norm(P0b - P0, axis=2).ravel() < a.fb_px)
            out[j][cq][fq[ok]] = P1r.reshape(-1, 2)[ok]
            for f in fq[ok]:
                left[cq, f] = []
    n_try += len(cand); n_ok += sum(not np.array_equal(out[j][c][f], feats[j][c]["qpts"][f]) for c, f in cand)
    if j % 200 == 0:
        print(f"  keyframe {j} of {len(kfs)}: {n_ok} of {n_try} refined, {time.time() - t0:.0f}s", flush=True)

shift = np.concatenate([np.linalg.norm(out[k][c] - feats[k][c]["qpts"], axis=1) for k in range(len(kfs)) for c in (0, 1)])
pickle.dump(out, open(fcache + ".lk.pkl", "wb"))
print(f"refined {n_ok} of {n_try} views ({100 * n_ok / max(n_try, 1):.0f}%); moved: median {np.median(shift[shift > 0]):.2f} px "
      f"of those moved, {time.time() - t0:.0f}s -> {fcache}.lk.pkl", flush=True)
