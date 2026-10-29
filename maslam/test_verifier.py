"""Offline test: can SuperPoint+LightGlue inlier count separate the 1 true loop
from the 23 false ones that MapAnything verification waved through?"""
import re
import numpy as np
import torch
from lightglue import LightGlue, SuperPoint
from lightglue.utils import load_image, rbd

BASE = "/home/hari/lamaria/data/training/R_13_15cp"
dev = "cuda"
ext = SuperPoint(max_num_keypoints=1024).eval().to(dev)
mat = LightGlue(features="superpoint").eval().to(dev)

# kf ts -> image path
stamps = []
for line in open(f"{BASE}/camstamp_cam0.txt"):
    ts, name = line.split()
    stamps.append((float(ts), f"{BASE}/R_13_15cp/aria/cam0/data/{name}"))
st = np.array([s[0] for s in stamps])
traj = np.loadtxt("/home/hari/lamaria/phase1/R_13_loop.txt")
kf_ts = traj[:, 0]
def img_of(kf):
    k = int(np.argmin(np.abs(st - kf_ts[kf])))
    return stamps[k][1]

loops = []
for line in open("/home/hari/lamaria/maslam/f_r13l.out", errors="ignore"):
    m = re.search(r"\[LOOP\] kf(\d+) <-> kf(\d+) sim=([\d.]+)", line)
    if m: loops.append((int(m.group(1)), int(m.group(2))))
pgt = np.loadtxt(f"{BASE}/pgt.txt"); pt, pp = pgt[:,0]/1e9, pgt[:,1:4]
def ttrue(i, j):
    ii = min(np.searchsorted(pt, kf_ts[i]), len(pt)-1); jj = min(np.searchsorted(pt, kf_ts[j]), len(pt)-1)
    if abs(pt[ii]-kf_ts[i]) > 0.5 or abs(pt[jj]-kf_ts[j]) > 0.5: return None
    return float(np.linalg.norm(pp[ii]-pp[jj]))

print("kf_i<->kf_j   true_dist  n_matches  mean_score  verdict")
with torch.no_grad():
    for i, j in loops:
        tt = ttrue(i, j)
        im0 = load_image(img_of(i)).to(dev); im1 = load_image(img_of(j)).to(dev)
        f0 = ext.extract(im0); f1 = ext.extract(im1)
        out = mat({"image0": f0, "image1": f1})
        out = rbd(out); n = int((out["matches0"] > -1).sum())
        sc = out["matching_scores0"]; ms = float(sc[sc > 0].mean()) if (sc > 0).any() else 0.0
        lab = "?" if tt is None else ("TRUE-LOOP" if tt < 12 else "false")
        print(f"kf{i}<->kf{j}  {tt if tt is not None else -1:8.1f}m  {n:5d}  {ms:.3f}  {lab}", flush=True)
print("DONE")
