"""Stage-2 training data: per-keyframe DINOv2 descriptors + pGT poses for all
training sequences, plus mined revisit positives / hard negatives."""
import os, sys, glob, json
import numpy as np, torch
sys.path.insert(0, "/home/hari/lamaria/maslam")
from loopclosure import SpatialMemory

OUT = "/home/hari/lamaria/memdata"; os.makedirs(OUT, exist_ok=True)
ROOT = "/home/hari/lamaria/data/training"
KF_STRIDE = 10   # every 10th subsampled frame (~1 Hz) is plenty for place memory

mem = SpatialMemory()
seqs = sorted(os.listdir(ROOT))
for seq in seqs:
    base = f"{ROOT}/{seq}"
    if not os.path.isfile(f"{base}/pgt.txt"): continue
    if os.path.isfile(f"{OUT}/{seq}.npz"): print(f"skip {seq} (done)", flush=True); continue
    stamps = []
    for line in open(f"{base}/camstamp_cam0.txt"):
        ts, name = line.split(); stamps.append((float(ts), f"{base}/{seq}/aria/cam0/data/{name}"))
    stamps = stamps[::2][::KF_STRIDE]
    pgt = np.loadtxt(f"{base}/pgt.txt"); pt, pp = pgt[:, 0] / 1e9, pgt[:, 1:4]
    descs, poses, times = [], [], []
    for ts, path in stamps:
        i = int(np.searchsorted(pt, ts))
        if i >= len(pt) or abs(pt[min(i, len(pt)-1)] - ts) > 0.1: continue
        descs.append(mem.describe(path)); poses.append(pp[i]); times.append(ts)
    D, P, T = np.array(descs, np.float32), np.array(poses, np.float32), np.array(times)
    # mine pairs
    pos, hneg = [], []
    for i in range(len(T)):
        dt = np.abs(T - T[i]); dist = np.linalg.norm(P - P[i], axis=1)
        sim = D @ D[i]
        for j in np.where((dt > 75) & (dist < 5.0))[0]:
            if j > i: pos.append((i, int(j)))
        for j in np.where((dt > 75) & (dist > 25.0) & (sim > 0.55))[0]:
            if j > i: hneg.append((i, int(j)))
    np.savez(f"{OUT}/{seq}.npz", desc=D, pos3=P, t=T,
             pos_pairs=np.array(pos, np.int32).reshape(-1, 2),
             hard_negs=np.array(hneg, np.int32).reshape(-1, 2))
    print(f"{seq}: {len(T)} kf, {len(pos)} revisit pairs, {len(hneg)} hard negs", flush=True)
print("MEMDATA_DONE", flush=True)
