"""GT-free test of the stereo rig: per landmark, depth from stereo (cam0-cam1, factory extrinsic) vs depth from motion
(our IMU-scaled global pass, no stereo). Fit 1/Z_stereo = a / Z_motion + c over binned inverse depth:
  toe-in (cam1 rotated about the vertical by delta)  -> a = 1, c = delta / B   (offset in inverse depth)
  baseline or focal error                             -> c = 0, a = 1/k        (constant depth ratio k)

usage: python stereo_depth.py <scratch dir> <tag> <seq> <calib.npy|none> [segment s]
"""
import os
import pickle
import sys

import cv2
import numpy as np
import yaml



def toe_rot(b1, deg):
    """rotation of cam1 by deg about the toe-in axis: normal to the baseline b1 (in cam1) and the optical axis"""
    ax = np.cross([0, 0, 1.0], b1)
    return cv2.Rodrigues(ax / np.linalg.norm(ax) * np.radians(deg))[0]


sd, r, q, calf = sys.argv[1:5]
seg = float(sys.argv[5]) if len(sys.argv) > 5 else 0
base = f"/Users/hari/paper/lamaria_data/training/{q}"
cal = np.load(f"/Users/hari/paper/lamaria_code/maslam/{calf}") if calf != "none" else np.zeros(7)
Ks, Tbc = {}, {}
for c in (0, 1):   # as window_ba.py builds them
    y = yaml.safe_load(open(f"{base}/calib_cam{c}.yaml"))
    fx, fy, cx, cy = y["calibration"][:4]
    Ks[c] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    T = np.array(y["Tic"], float)
    Rd = cv2.Rodrigues(np.deg2rad(cal[1 + 3 * c: 4 + 3 * c]))[0]
    Tbc[c] = np.block([[Rd @ T[:3, :3], (Rd @ T[:3, 3])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
T01 = np.linalg.inv(Tbc[0]) @ Tbc[1]   # cam1 -> cam0
if os.environ.get("TOE_FIX"):   # rotate cam1 about the axis normal to the baseline and its optical axis (the toe-in axis)
    b1 = np.linalg.inv(T01)[:3, 3]
    Tbc[1] = Tbc[1] @ np.block([[toe_rot(b1, float(os.environ["TOE_FIX"])), np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
    T01 = np.linalg.inv(Tbc[0]) @ Tbc[1]
B = np.linalg.norm(T01[:3, 3])
E01 = np.cross(np.eye(3), T01[:3, 3]) @ T01[:3, :3]
P0 = Ks[0] @ np.eye(3, 4)
P1 = Ks[1] @ np.linalg.inv(T01)[:3]

feats = pickle.load(open(f"{sd}/bzr_{r}.txt.sift1500c0.01.pkl", "rb"))
st = np.load(f"{sd}/f3p_bzr{r}.txt.states.npz")
lm = np.load(f"{sd}/f3p_bzr{r}.txt.lms.npz")
X_of = {(int(k), int(f)): x for (k, c, f), x in zip(lm["obs"], lm["X"]) if c == 0}
bf = cv2.BFMatcher(cv2.NORM_L2)
rows = []   # t, 1/Z_motion, 1/Z_stereo
for k in range(0, len(feats), 2):
    v0, v1 = feats[k][0], feats[k][1]
    if len(v0["qdesc"]) < 20 or len(v1["qdesc"]) < 20:
        continue
    good = [m for m, m2 in (p for p in bf.knnMatch(v0["qdesc"], v1["qdesc"], k=2) if len(p) == 2) if m.distance < 0.8 * m2.distance]
    good = [m for m in good if (k, m.queryIdx) in X_of]
    if not good:
        continue
    p0 = np.float64([v0["qpts"][m.queryIdx] for m in good]); p1 = np.float64([v1["qpts"][m.trainIdx] for m in good])
    x0 = np.c_[p0, np.ones(len(p0))] @ np.linalg.inv(Ks[0]).T; x1 = np.c_[p1, np.ones(len(p1))] @ np.linalg.inv(Ks[1]).T
    l0, l1 = x1 @ E01.T, x0 @ E01
    samp = np.einsum("ij,ij->i", x0, l0) ** 2 / (l0[:, 0] ** 2 + l0[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2)
    ok = np.sqrt(samp) * Ks[0][0, 0] < 1.5
    if ok.sum() < 5:
        continue
    Xs = cv2.triangulatePoints(P0, P1, p0[ok].T, p1[ok].T); zs = Xs[2] / Xs[3]
    Tw0 = st["T"][k] @ Tbc[0]
    Xm = np.array([X_of[(k, m.queryIdx)] for m, o in zip(good, ok) if o])
    zm = ((Xm - Tw0[:3, 3]) @ Tw0[:3, :3])[:, 2]
    keep = (zm > 1.0) & (zm < 80) & (zs > 0.3)
    rows += [(st["t"][k], 1 / a, 1 / b) for a, b in zip(zm[keep], zs[keep])]
d = np.array(rows)


def fit(d):
    """binned in 1/Z_motion (median per bin, robust to bad matches), then a line"""
    edges = np.quantile(d[:, 1], np.linspace(0, 1, 11))
    u, v = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d[:, 1] >= lo) & (d[:, 1] < hi)
        if m.sum() > 20:
            u.append(np.median(d[m, 1])); v.append(np.median(d[m, 2]))
    u, v = np.array(u), np.array(v)
    (a, c), *_ = np.linalg.lstsq(np.c_[u, np.ones(len(u))], v, rcond=None)
    toe = np.degrees(np.median(v - u) * B)   # pure toe-in, a fixed at 1
    rat = np.median(u / v)                    # pure ratio, c fixed at 0
    res_t = np.std(v - u - np.median(v - u)); res_r = np.std(u / v - rat) * np.mean(v)
    return a, c, toe, rat, res_t, res_r, u, v


a, c, toe, rat, rt, rr, u, v = fit(d)
print(f"{q} {calf}: {len(d)} landmarks, B {B:.4f} m | free fit a {a:.3f} c {c:+.4f}/m | toe-in only {toe:+.4f} deg (resid {rt:.4f}) "
      f"| ratio only Z_s/Z_m {rat:.3f} (resid {rr:.4f})")
print("   1/Zm bins:", np.round(u, 3).tolist()); print("   1/Zs bins:", np.round(v, 3).tolist())
if seg:
    for t0 in np.arange(d[0, 0], d[-1, 0], seg):
        m = (d[:, 0] >= t0) & (d[:, 0] < t0 + seg)
        if m.sum() > 150:
            a, c, toe, rat, *_ = fit(d[m])
            print(f"   {t0 - d[0, 0]:4.0f}s n {m.sum():5d} a {a:.3f} c {c:+.4f} toe-in {toe:+.4f} deg ratio {rat:.3f}")
