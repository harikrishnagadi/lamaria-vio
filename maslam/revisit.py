"""Close the revisits of a finished BA pass, as visloc-rs's `loops` + `loop-correct` (docs/lamaria_batch_ba.md, Revisits).

Added straight to a solve, revisit matches do not close a loop the trajectory drifted on: the triangulation check and the
outlier rejection drop exactly the revisit observations that are a metre off. So, after a pass (window_ba.py --span 0):
1. Revisit pairs: keyframes more than --min_gap apart but within --max_dist m (by the pass) whose cameras look in similar
   directions. SIFT matched without a pose prior (mutual nearest neighbour, ratio test), kept with >= --min_inliers
   essential-matrix inliers and a rotation within --max_rot deg of the pass's.
2. Loop edges: a's features that are observations of the pass's landmarks give 3D points; PnP places b against them (and a
   against b's). An edge disagreeing with the pass by more than BASE + RATE * (time between the visits) m or MAX_ROT deg
   is dropped as implausible drift.
3. A pose graph (the pass's consecutive relative poses + Cauchy loop edges) moves the keyframes; each frame of the pass's
   output rides on its keyframe's correction.
Writes <out> (corrected trajectory, the next pass's --init) and <out>.revisits.npz (the matches, its --revisits).
usage: python revisit.py <run>.txt R_01_easy <pass>.txt --calib calib_devA_rect.npy --out <pass>.txt.rv.loop
"""
import argparse
import multiprocessing as mp
import os
import pickle

import cv2
import gtsam
import numpy as np
import yaml
from gtsam.symbol_shorthand import X
from scipy.spatial.transform import Rotation as Rot

ap = argparse.ArgumentParser()
ap.add_argument("run", help="v4 run (.loopdb.pkl and the SIFT cache beside it)")
ap.add_argument("seq")
ap.add_argument("pass_out", help="window_ba.py --span 0 output (.first, .states.npz and .lms.npz beside it)")
ap.add_argument("--out", required=True)
ap.add_argument("--data_root", default="/Users/hari/paper/lamaria_data/training")
ap.add_argument("--calib")
ap.add_argument("--sift", type=int, default=1500)
ap.add_argument("--contrast", type=float, default=0.01)
ap.add_argument("--min_gap", type=int, default=64, help="keyframes between the two visits")
ap.add_argument("--max_dist", type=float, default=15.0, help="horizontal distance of the two keyframes (m)")
ap.add_argument("--max_axis_angle", type=float, default=60.0)
ap.add_argument("--step", type=int, default=2, help="candidate keyframe stride")
ap.add_argument("--min_inliers", type=int, default=25, help="essential-matrix inliers to accept a pair")
ap.add_argument("--max_rot", type=float, default=10.0, help="largest disagreement with the pass's rotation (deg)")
ap.add_argument("--pnp_inliers", type=int, default=15)
ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="processes for the pair checks (the result does not depend on it)")
ap.add_argument("--gate", type=float, nargs=3, default=[0.3, 0.01, 2.0], metavar=("BASE", "RATE", "MAX_ROT"))
a = ap.parse_args()
inv = np.linalg.inv

kfs = pickle.load(open(a.run + ".loopdb.pkl", "rb"))["kfs"]
feats = pickle.load(open(a.run + f".sift{a.sift}c{a.contrast}.pkl", "rb"))
st, lms = np.load(a.pass_out + ".states.npz"), np.load(a.pass_out + ".lms.npz")
T, kt, n = st["T"], st["t"], len(st["T"])
assert n == len(kfs) == len(feats)
cal = np.load(a.calib) if a.calib else np.zeros(7)
Ks, Tbc = {}, {}
for c in (0, 1):   # as window_ba.py
    y = yaml.safe_load(open(f"{a.data_root}/{a.seq}/calib_cam{c}.yaml"))
    fx, fy, cx, cy = y["calibration"][:4]
    Ks[c] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    Tc = np.array(y["Tic"], float)
    Rd = cv2.Rodrigues(np.deg2rad(cal[1 + 3 * c: 4 + 3 * c]))[0]
    Tbc[c] = np.block([[Rd @ Tc[:3, :3], (Rd @ Tc[:3, 3])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
Twc = {(k, c): T[k] @ Tbc[c] for k in range(n) for c in (0, 1)}

# ---- 1. revisit pairs ----
ks = np.arange(0, n, a.step)
p = T[ks, :2, 3]
d = np.linalg.norm(p[:, None] - p[None], axis=2)
ia, ib = np.nonzero((ks[None, :] - ks[:, None] > a.min_gap) & (d < a.max_dist))
cos_max = np.cos(np.radians(a.max_axis_angle))
tasks = [(int(ks[i]), ca, int(ks[j]), cb) for i, j in zip(ia, ib) for ca in (0, 1) for cb in (0, 1)
         if Twc[ks[i], ca][:3, 2] @ Twc[ks[j], cb][:3, 2] >= cos_max]
print(f"{len(ia)} revisit keyframe pairs, {len(tasks)} image pairs to verify", flush=True)
bf = cv2.BFMatcher(cv2.NORM_L2)


def verify(task):
    """one image pair: its mutual ratio-test matches if an essential matrix keeps enough of them and agrees with the
    pass's relative rotation; None if too few, "rot" if the rotation disagrees"""
    ka, ca, kb, cb = task
    fa, fb = feats[ka][ca], feats[kb][cb]
    if min(len(fa["qdesc"]), len(fb["qdesc"])) < a.min_inliers:
        return None
    best_a = np.full(len(fb["qdesc"]), -1)
    for m in bf.match(fb["qdesc"], fa["qdesc"]):
        best_a[m.queryIdx] = m.trainIdx
    m = np.array([(i, m0.trainIdx) for i, (m0, m1) in enumerate(bf.knnMatch(fa["qdesc"], fb["qdesc"], k=2))
                  if m0.distance < 0.8 * m1.distance and m0.distance < 300 and best_a[m0.trainIdx] == i], int).reshape(-1, 2)
    if len(m) < a.min_inliers:
        return None
    pa = cv2.undistortPoints(fa["qpts"][m[:, 0]][:, None].astype(np.float64), Ks[ca], None)[:, 0]
    pb = cv2.undistortPoints(fb["qpts"][m[:, 1]][:, None].astype(np.float64), Ks[cb], None)[:, 0]
    E, mask = cv2.findEssentialMat(pa, pb, np.eye(3), cv2.RANSAC, 0.999, 1.0 / Ks[cb][0, 0])
    if E is None or mask is None or E.shape != (3, 3) or mask.sum() < a.min_inliers:
        return None
    mask = mask.ravel().astype(bool)
    _, R_est, _, _ = cv2.recoverPose(E, pa[mask], pb[mask], np.eye(3))
    R_ba = Twc[kb, cb][:3, :3].T @ Twc[ka, ca][:3, :3]
    if np.degrees(np.arccos(np.clip((np.trace(R_est.T @ R_ba) - 1) / 2, -1, 1))) > a.max_rot:
        return "rot"
    return m[mask]


pairs, matches, by_rot = [], [], 0
with mp.get_context("fork").Pool(a.jobs) as pool:
    for task, res in zip(tasks, pool.imap(verify, tasks, chunksize=16)):   # merged in the serial order
        if isinstance(res, str):
            by_rot += 1
        elif res is not None:
            pairs += [task] * len(res)
            matches.append(res)
pairs = np.array(pairs, int).reshape(-1, 4)
matches = np.concatenate(matches) if matches else np.zeros((0, 2), int)
np.savez(a.out + ".revisits.npz", pairs=pairs, matches=matches)
n_img = len(np.unique(pairs, axis=0))
print(f"verified {n_img} image pairs ({len(np.unique(pairs[:, [0, 2]], axis=0))} keyframe pairs), {len(matches)} matches, "
      f"{by_rot} rejected by rotation", flush=True)

# ---- 2. loop edges by PnP against the pass's landmarks ----
lookup = {tuple(o): x for o, x in zip(lms["obs"].tolist(), lms["X"])}


def edge(k3, c3, f3, k2, c2, f2):
    """relative pose k3 -> k2 with k2's body placed by PnP against landmarks seen by features f3 of (k3, c3)"""
    ok = [i for i, f in enumerate(f3) if (k3, c3, f) in lookup]
    if len(ok) < a.pnp_inliers:
        return None
    P3 = np.array([lookup[k3, c3, f3[i]] for i in ok])
    P2 = feats[k2][c2]["qpts"][f2[ok]].astype(np.float64)
    Tcw = inv(Twc[k2, c2])
    rvec, tvec = cv2.Rodrigues(Tcw[:3, :3])[0], Tcw[:3, 3:].copy()
    found, rvec, tvec, inl = cv2.solvePnPRansac(P3, P2, Ks[c2], None, rvec, tvec, useExtrinsicGuess=True,
                                                iterationsCount=200, reprojectionError=3.0, confidence=0.999)
    if not found or inl is None or len(inl) < a.pnp_inliers:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(P3[inl[:, 0]], P2[inl[:, 0]], Ks[c2], None, rvec, tvec)
    Tcw = np.eye(4); Tcw[:3, :3] = cv2.Rodrigues(rvec)[0]; Tcw[:3, 3] = tvec.ravel()
    rel = inv(T[k3]) @ inv(Tcw) @ inv(Tbc[c2])
    dev = inv(inv(T[k3]) @ T[k2]) @ rel
    return k3, k2, rel, np.degrees(np.linalg.norm(Rot.from_matrix(dev[:3, :3]).as_rotvec())), np.linalg.norm(dev[:3, 3])


edges, gated = [], 0
for key in np.unique(pairs, axis=0):
    rows = np.all(pairs == key, axis=1)
    ka, ca, kb, cb = key.tolist()
    for e in (edge(ka, ca, matches[rows, 0], kb, cb, matches[rows, 1]), edge(kb, cb, matches[rows, 1], ka, ca, matches[rows, 0])):
        if e is None:
            continue
        if e[4] > a.gate[0] + a.gate[1] * abs(kt[e[1]] - kt[e[0]]) or e[3] > a.gate[2]:
            gated += 1
            continue
        edges.append(e)
print(f"{len(edges)} loop edges, {gated} more over the drift gate", flush=True)

# ---- 3. pose graph, spread over the pass's frames ----
new_T = T.copy()
if edges:
    dev = np.array([e[4] for e in edges])
    print(f"  disagreement with the pass: median {np.median(dev):.2f} m, p90 {np.percentile(dev, 90):.2f} m", flush=True)
    g, vals = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for k in range(n):
        vals.insert(X(k), gtsam.Pose3(T[k]))
    g.add(gtsam.PriorFactorPose3(X(0), gtsam.Pose3(T[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    odo = gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.full(3, 2e-4), np.full(3, 0.02)])
    for k in range(n - 1):
        g.add(gtsam.BetweenFactorPose3(X(k), X(k + 1), gtsam.Pose3(inv(T[k]) @ T[k + 1]), odo))
    loop = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(1.0),
                                          gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.full(3, 0.005), np.full(3, 0.1)]))
    for k3, k2, rel, _, _ in edges:
        g.add(gtsam.BetweenFactorPose3(X(k3), X(k2), gtsam.Pose3(rel), loop))
    res = gtsam.LevenbergMarquardtOptimizer(g, vals, gtsam.LevenbergMarquardtParams()).optimize()
    new_T = np.array([res.atPose3(X(k)).matrix() for k in range(n)])
    moved = np.linalg.norm(new_T[:, :3, 3] - T[:, :3, 3], axis=1)
    print(f"pose graph: error {g.error(vals):.4g} -> {g.error(res):.4g}; keyframes moved {np.median(moved):.2f} m median, "
          f"{moved.max():.2f} m max", flush=True)
tr = np.loadtxt(a.pass_out + ".first")
kf_frames = np.array([k["i"] for k in kfs])
assert len(tr) > kf_frames[-1]
rows = []
for fi, row in enumerate(tr):   # as window_ba.py's output: each frame rides on the last keyframe at or before it
    k = max(int(np.searchsorted(kf_frames, fi, side="right")) - 1, 0)
    Tq = np.eye(4); Tq[:3, :3] = Rot.from_quat(row[4:8]).as_matrix(); Tq[:3, 3] = row[1:4]
    Tq = new_T[k] @ inv(T[k]) @ Tq
    rows.append([row[0], *Tq[:3, 3], *Rot.from_matrix(Tq[:3, :3]).as_quat()])
np.savetxt(a.out, np.array(rows), fmt="%.0f" + " %.6f" * 3 + " %.9f" * 4)
print(f"wrote {a.out} and {a.out}.revisits.npz", flush=True)
