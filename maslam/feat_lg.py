#!/usr/bin/env python3
"""feat_lg.py <run> <seq> [window_ba's --calib/--offsets/--stereo/--stereo_zmax/--sift/--contrast]: ALIKED features and
LightGlue matches in place of window_ba's SIFT + ratio test, written as the two caches window_ba reads (its --causal
.edges cache), so window_ba runs unchanged on <run>. Same essential-matrix check per pair and the same stereo Sampson /
depth filter as window_ba. Runs in ~/paper/envs/lg (torch, LightGlue)."""
import sys

sys.modules["pycolmap"] = None   # pycolmap ships its own libomp; with torch's that aborts (OMP Error #15)
import argparse
import pickle
import time

import cv2   # before torch: the other order also aborts on the two OpenMP runtimes
import numpy as np
import torch
import yaml
from lightglue import ALIKED, LightGlue

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("seq")
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
ap.add_argument("--calib")
ap.add_argument("--offsets", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256])
ap.add_argument("--stereo", type=float, default=2)
ap.add_argument("--stereo_zmax", type=float, default=5)
ap.add_argument("--max_kp", type=int, default=2048)
ap.add_argument("--sift", type=int, default=1500, help="only names the caches as window_ba --sift/--contrast/--min_obs expects")
ap.add_argument("--contrast", type=float, default=0.01)
ap.add_argument("--min_obs", type=int, default=3)
a = ap.parse_args()

kfs = pickle.load(open(a.run + ".loopdb.pkl", "rb"))["kfs"]
base = f"{a.data_root}/{a.seq}"
cal = np.load(a.calib) if a.calib else np.zeros(7)
Ks, Tbc = {}, {}
for c in (0, 1):   # as window_ba
    y = yaml.safe_load(open(f"{base}/calib_cam{c}.yaml"))
    fx, fy, cx, cy = y["calibration"][:4]
    Ks[c] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    T = np.array(y["Tic"], float)
    Rd = cv2.Rodrigues(np.deg2rad(cal[1 + 3 * c: 4 + 3 * c]))[0]
    Tbc[c] = np.block([[Rd @ T[:3, :3], (Rd @ T[:3, 3])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
inv = np.linalg.inv
T01 = inv(Tbc[0]) @ Tbc[1]
E01 = np.cross(np.eye(3), T01[:3, 3]) @ T01[:3, :3]

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ext = ALIKED(max_num_keypoints=a.max_kp).eval().to(dev)
lg = LightGlue(features="aliked").eval().to(dev)
names = {c: np.loadtxt(f"{base}/camstamp_cam{c}.txt", dtype=str)[10:] for c in (0, 1)}   # window_ba's frame list

t0 = time.time()
feats, lgf = [], []
with torch.inference_mode():
    for k in kfs:
        f, g = {}, {}
        for c in (0, 1):
            assert abs(float(names[c][k["i"], 0]) - k["t"]) < 0.02, "keyframe index does not match the image list"
            im = cv2.imread(f"{base}/{a.seq}/aria/cam{c}/data/{names[c][k['i'], 1]}", cv2.IMREAD_GRAYSCALE)
            x = torch.from_numpy(im).float().div(255)[None].repeat(3, 1, 1).to(dev)
            r = ext.extract(x)
            g[c] = r
            f[c] = dict(qpts=r["keypoints"][0].cpu().numpy().astype(np.float32), qdesc=r["descriptors"][0].cpu().numpy().astype(np.float32))
        feats.append(f)
        lgf.append(g)
print(f"ALIKED: {np.mean([len(f[0]['qpts']) for f in feats]):.0f} per image, {time.time() - t0:.0f}s", flush=True)


def lg_match(ga, gb):   # LightGlue matches (index in a, index in b)
    m = lg({"image0": ga, "image1": gb})["matches"][0].cpu().numpy()
    return m[:, 0], m[:, 1]


t0 = time.time()
edges, n_pairs, n_stereo = [], 0, 0
with torch.inference_mode():
    for j in range(len(kfs)):
        cv2.setRNGSeed(j)
        edges.append([])
        if j % 100 == 0:
            print(f"  matching keyframe {j} of {len(kfs)}, {time.time() - t0:.0f}s", flush=True)
        for d in a.offsets:
            i = j - d
            if i < 0:
                break
            for c in (0, 1):
                mi, mj = lg_match(lgf[i][c], lgf[j][c])
                if len(mi) < 15:
                    continue
                pi = np.float64(feats[i][c]["qpts"][mi]); pj = np.float64(feats[j][c]["qpts"][mj])
                E, inl = cv2.findEssentialMat(pi, pj, Ks[c], cv2.RANSAC, 0.999, 1.0)
                if E is None or inl is None or inl.sum() < 15:
                    continue
                edges[j].append((i, c, [(int(fi), int(fj)) for fi, fj, ok in zip(mi, mj, inl.ravel()) if ok]))
                n_pairs += 1
        m0, m1 = lg_match(lgf[j][0], lgf[j][1])
        if a.stereo and len(m0):
            x0 = np.c_[np.float64(feats[j][0]["qpts"][m0]), np.ones(len(m0))] @ inv(Ks[0]).T
            x1 = np.c_[np.float64(feats[j][1]["qpts"][m1]), np.ones(len(m1))] @ inv(Ks[1]).T
            l0, l1 = x1 @ E01.T, x0 @ E01
            r = np.einsum("ij,ij->i", x0, l0)
            sampson = r ** 2 / (l0[:, 0] ** 2 + l0[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2)
            keep = np.sqrt(sampson) * Ks[0][0, 0] < a.stereo
            if a.stereo_zmax:
                Xh = cv2.triangulatePoints(np.eye(3, 4), inv(T01)[:3], x0[:, :2].T, x1[:, :2].T)
                z = Xh[2] / Xh[3]
                keep &= (z > 0.3) & (z < a.stereo_zmax)
            st = [(int(f0), int(f1)) for f0, f1, ok in zip(m0, m1, keep) if ok]
            n_stereo += len(st)
            edges[j].append((j, -1, st))

pre = a.run + f".sift{a.sift}c{a.contrast}"
pickle.dump(feats, open(pre + ".pkl", "wb"))
cache = pre + f"m{a.min_obs}.tracks{'_'.join(map(str, a.offsets))}" + (f"s{a.stereo:g}" if a.stereo else "") \
    + (f"z{a.stereo_zmax:g}" if a.stereo_zmax and a.stereo else "") + ".edges.r.pkl"   # window_ba's --causal cache name
pickle.dump((edges, n_pairs), open(cache, "wb"))
print(f"LightGlue: {n_pairs} verified pairs, {n_stereo} stereo matches, {time.time() - t0:.0f}s -> {cache}", flush=True)
