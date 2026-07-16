"""Fused MapAnything reconstruction along an estimated trajectory -> viz binary.
Output: recon_<seq>.bin  float32 [x y z intensity] per point (est world frame)
        recon_<seq>.json trajectories (est + GT mapped into est frame)"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
import yaml

from frontend import MapAnythingFrontend

SEQ = sys.argv[1] if len(sys.argv) > 1 else "R_01_easy"
TRAJ = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(f"~/lamaria/phase1/table2/{SEQ}_max.txt")
CKPT = os.path.expanduser("~/lamaria/ft/ckpts/best.pt")
D = os.path.expanduser(f"~/lamaria/data/training/{SEQ}")
V = os.path.expanduser("~/lamaria/viz")
STRIDE = 2          # every 2nd keyframe
THIN = 6

a = np.loadtxt(TRAJ)
ts = a[:, 0].copy(); ts = np.where(ts > 1e7, ts / 1e9, ts)
T_wb = np.zeros((len(a), 4, 4)); T_wb[:, 3, 3] = 1
T_wb[:, :3, :3] = Rotation.from_quat(a[:, 4:8]).as_matrix()
T_wb[:, :3, 3] = a[:, 1:4]

_c = yaml.safe_load(open(f"{D}/calib_cam0.yaml"))
Tic = np.array(_c["Tic"], dtype=np.float64)

stamps = []
for line in open(f"{D}/camstamp_cam0.txt"):
    t, name = line.split()
    stamps.append((float(t), f"{D}/{SEQ}/aria/cam0/data/{name}"))
st_t = np.array([s[0] for s in stamps])

fe = MapAnythingFrontend(ckpt=CKPT)
pts_all = []
kfs = list(range(0, len(a), STRIDE))
for n, i in enumerate(kfs):
    # window: this kf + up to 7 previous kf images (matched by timestamp)
    idxs = [int(np.abs(st_t - ts[j]).argmin()) for j in range(max(0, i - 7), i + 1)]
    paths = [stamps[k][1] for k in idxs]
    try:
        with torch.no_grad():
            from mapanything.utils.image import load_images
            views = load_images(paths)
            outs = fe.model.infer(views, memory_efficient_inference=True)
    except Exception:
        continue
    v = len(paths) - 1                      # newest view only
    o = outs[v]
    pose_w = np.stack([oo["camera_poses"][0].detach().cpu().numpy() for oo in outs])[v].astype(np.float64)
    P = o["pts3d"][0].detach().cpu().numpy()          # (H,W,3) window frame
    M = o["mask"][0].detach().cpu().numpy().squeeze() > 0.5
    H, W = P.shape[:2]
    img = np.asarray(Image.open(paths[v]).convert("L").resize((W, H)), dtype=np.float32) / 255.0
    Pf = P.reshape(-1, 3)[M.reshape(-1)][::THIN]
    If = img.reshape(-1)[M.reshape(-1)][::THIN]
    # window frame -> newest camera frame -> world (est trajectory)
    Ti = np.linalg.inv(pose_w)
    Pc = (Ti[:3, :3] @ Pf.T).T + Ti[:3, 3]
    T_wc = T_wb[i] @ Tic
    Pw = (T_wc[:3, :3] @ Pc.T).T + T_wc[:3, 3]
    keep = np.linalg.norm(Pc, axis=1) < 25.0          # drop far/sky points
    pts_all.append(np.column_stack([Pw[keep], If[keep]]).astype(np.float32))
    if n % 20 == 0:
        print(f"{n}/{len(kfs)} kf, {sum(len(p) for p in pts_all):,} pts", flush=True)

pts = np.concatenate(pts_all)
vox = np.unique(np.floor(pts[:, :3] / 0.06).astype(np.int64), axis=0, return_index=True)[1]
pts = pts[vox]
if len(pts) > 4_000_000:
    pts = pts[np.random.default_rng(0).choice(len(pts), 4_000_000, replace=False)]
pts.tofile(f"{V}/recon_{SEQ}.bin")

# trajectories: est (world frame) + GT mapped into est frame via inverse Umeyama
g = np.loadtxt(f"{D}/pgt.txt")
gt_t, gt_p = g[:, 0] / 1e9, g[:, 1:4]
idx = np.clip(np.searchsorted(gt_t, ts), 1, len(gt_t) - 1)
pick = np.where(np.abs(ts - gt_t[idx - 1]) < np.abs(ts - gt_t[idx]), idx - 1, idx)
ok = np.abs(gt_t[pick] - ts) < 0.05
src, dst = a[ok][:, 1:4], gt_p[pick[ok]]
mu_s, mu_d = src.mean(0), dst.mean(0)
U, S, Vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s) / len(src))
sgn = np.eye(3)
if np.linalg.det(U) * np.linalg.det(Vt) < 0: sgn[2, 2] = -1
R = U @ sgn @ Vt
s = np.trace(np.diag(S) @ sgn) / ((src - mu_s) ** 2).sum() * len(src)
t = mu_d - s * R @ mu_s
Rin, sin_ = R.T, 1.0 / s
gt_est = (sin_ * (Rin @ (gt_p[:: max(1, len(gt_p) // 3000)] - t).T)).T
json.dump({"est": a[:, 1:4].round(3).tolist(), "gt": gt_est.round(3).tolist(),
           "n_pts": int(len(pts))}, open(f"{V}/recon_{SEQ}.json", "w"))
print(f"RECON_DONE {len(pts):,} pts", flush=True)
