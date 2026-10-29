"""Point cloud + trajectories for the three.js path viewer (web files: cloud.bin, paths.json).

All in the pGT frame (z up), every estimate Sim3-aligned to the pGT as evo -as; the FoundationVIO cloud rides on
FoundationVIO's Sim3. cloud.bin = int16 xyz [cm, about `center`] for N points, then uint8 gray for N points.
usage: python export_web.py R_01_easy --cloud <run>/slam_clouds_downsampled --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--cloud", help="FoundationVIO slam_clouds_downsampled; without it the viewer gets no cloud (it draws a ground grid)")
ap.add_argument("--out", required=True)
ap.add_argument("--fvio", default="fvio_da3l")
ap.add_argument("--fvio_note", default="DA3-Large, loop closure")
ap.add_argument("--show", nargs="+", default=["gt", "v4fac", "fvio", "odo"],
                help="paths in the viewer; fvio = the --fvio run, always aligned because the cloud rides on it")
ap.add_argument("--frame_step", type=int, default=4, help="camera-view frames: every Nth 20 Hz frame")
ap.add_argument("--voxel", type=float, default=0.05)
ap.add_argument("--max_pts", type=int, default=600_000)
ap.add_argument("--runs", default=str(Path.home() / "paper/lamaria_runs"))
a = ap.parse_args()

NAMES = {"gt": ("Ground truth", "Aria SLAM, LaMAria's reference"), "v4fac": ("v4", "factory extrinsic"),
         "v4chol": ("v4", "Cholesky solver, factory extrinsic"),
         "v4best": ("v4", "loop closure, Cholesky, one update per frame"),
         "v4g6": ("v4, tight gyro", "as v4, gyro bias random walk 1e-6"),
         "v4sift": ("Ours", "v4 + IMU-camera calibration + SIFT 240 s windows"),
         "v4sr": ("Ours", "v4 + calibration + SIFT windows + whole-walk BA with revisits"),
         "visloc_ba_online": ("visloc-rs online", "their 240 s windows, causal"),
         "visloc_ba_final": ("visloc-rs final", "+ pass after the walk (not real time)"), "odo": ("Old pipeline", "MASt3R odometry"),
         "fvio": ("FoundationVIO", a.fvio_note)}
PATHS = [(a.fvio if k == "fvio" else k, *NAMES[k]) for k in dict.fromkeys(a.show + (["fvio"] if a.cloud else []))]


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    S, D = src - ms, dst - md
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    W = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ W @ Vt
    s = (sig * np.diag(W)).sum() / (S ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


runs = Path(a.runs)
gt = np.loadtxt(runs / f"{a.seq}_gt.tum")
t0 = gt[0, 0]
out_paths, sims = [], {}
for key, name, note in PATHS:
    e = gt if key == "gt" else np.loadtxt(runs / (f"old/{a.seq}_{key}.tum" if key == "odo" else f"{a.seq}_{key}.tum"),
                                          comments="#")
    i = np.clip(np.searchsorted(gt[:, 0], e[:, 0]), 1, len(gt) - 1)
    i = np.where(np.abs(gt[i - 1, 0] - e[:, 0]) < np.abs(gt[i, 0] - e[:, 0]), i - 1, i)
    ok = np.abs(gt[i, 0] - e[:, 0]) < 0.1
    s, R, t = (1.0, np.eye(3), np.zeros(3)) if key == "gt" else umeyama(e[ok, 1:4], gt[i[ok], 1:4])
    sims[key] = (s, R, t)
    if key == a.fvio and "fvio" not in a.show:
        continue
    P = s * e[:, 1:4] @ R.T + t
    err = np.linalg.norm(P[ok] - gt[i[ok], 1:4], axis=1)
    tt, P = e[ok, 0] - t0, P[ok]
    keep = np.r_[True, np.diff(np.floor(tt * 10)) > 0]  # at most 10 Hz
    out_paths.append(dict(key=key, name=name, note=note, ate=round(float(np.sqrt((err ** 2).mean())), 3),
                          scale=round(float(s), 3), t=np.round(tt[keep], 2).tolist(),
                          xyz=np.round(P[keep] * 100).astype(int).ravel().tolist(),
                          err=np.round(err[keep] * 100).astype(int).tolist()))
    print(f"{key}: ATE {out_paths[-1]['ate']} m, scale {s:.3f}, {keep.sum()} samples")

pts, gray = np.zeros((0, 3)), np.zeros(0)
if a.cloud:
    pts, gray = [], []
    for f in sorted(Path(a.cloud).glob("*.ply")):
        c = o3d.io.read_point_cloud(str(f))
        pts.append(np.asarray(c.points)); gray.append(np.asarray(c.colors).mean(1))
    s, R, t = sims[a.fvio]
    pts, gray = s * np.concatenate(pts) @ R.T + t, np.concatenate(gray)
    zg = np.median(gt[:, 3])
    m = (pts[:, 2] > zg - 3) & (pts[:, 2] < zg + 10)
    pts, gray = pts[m], gray[m]
    _, first = np.unique(np.floor(pts / a.voxel).astype(np.int64), axis=0, return_index=True)  # one point per voxel
    pts, gray = pts[first], gray[first]
if len(pts) > a.max_pts:
    k = np.random.default_rng(0).choice(len(pts), a.max_pts, replace=False)
    pts, gray = pts[k], gray[k]
center = np.round(gt[:, 1:4].mean(0), 2)
q = np.round((pts - center) * 100)
assert not len(q) or np.abs(q).max() < 32767, "cloud wider than +-327 m about the centre: raise the int16 step"
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
with open(out / "cloud.bin", "wb") as f:
    f.write(q.astype("<i2").tobytes())
    f.write(np.clip(gray * 255, 0, 255).astype(np.uint8).tobytes())

# camera view: both SLAM cameras rotated upright (Aria mounts them sideways), side by side, every frame_step-th frame, packed into
# JPEG sheets (artifacts serve at most a few hundred files)
from PIL import Image  # noqa: E402

aria = Path.home() / "paper/lamaria_data/training" / a.seq / a.seq / "aria"
names = np.loadtxt(aria / "cam0/data.csv", delimiter=",", dtype=str)[::a.frame_step]
FW, FH, COLS, ROWS = 160, 212, 6, 8
sheets, frame_t = [], []
for k, (ts, name) in enumerate(names):
    if k % (COLS * ROWS) == 0:
        sheets.append(Image.new("L", (COLS * FW * 2, ROWS * FH)))
    j = k % (COLS * ROWS)
    for c, cam in enumerate(("cam0", "cam1")):
        im = Image.open(aria / cam / "data" / name).convert("L").rotate(-90, expand=True).resize((FW, FH), Image.LANCZOS)
        sheets[-1].paste(im, ((j % COLS) * FW * 2 + c * FW, (j // COLS) * FH))
    frame_t.append(round(int(ts) / 1e9 - t0, 3))
for k, sh in enumerate(sheets):
    sh.save(out / f"frames_{k:02d}.jpg", quality=72, optimize=True)
frames = dict(w=FW * 2, h=FH, cols=COLS, rows=ROWS, sheets=len(sheets), t=frame_t)
print(f"frames: {len(frame_t)} in {len(sheets)} sheets, "
      f"{sum((out / f'frames_{k:02d}.jpg').stat().st_size for k in range(len(sheets))) / 1e6:.1f} MB")

json.dump(dict(seq=a.seq, n=len(q), center=center.tolist(), duration=round(float(gt[-1, 0] - t0), 2),
               paths=out_paths, frames=frames), open(out / "paths.json", "w"), separators=(",", ":"))
print(f"cloud {len(q):,} pts, {(out / 'cloud.bin').stat().st_size / 1e6:.1f} MB; "
      f"paths.json {(out / 'paths.json').stat().st_size / 1e6:.2f} MB")
