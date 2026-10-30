"""Diagnosis (part 1 uses GT): why does the stereo pass lose to the IMU-only pass on some walks, toe-in fixed?
1. per 30 s segment, GT: position error after one global Sim3 and local scale excess (1/s - 1), mono vs stereo pass
2. GT-free: reprojection residuals of the stereo pass's landmarks, stereo (seen by cam0 and cam1 in one keyframe) vs
   mono, by image column, depth and time; landmarks holding two features of one image (bad track merges)

usage: python stereo_diag.py <scratch dir> <seq> <mono tag> <stereo tag> <calib.npy> <toe deg> [schedule]
"""
import pickle, sys
import cv2, numpy as np, yaml

sd, q, tm, ts, calf, toe = sys.argv[1:7]
sched = np.loadtxt(sys.argv[7], ndmin=2).T if len(sys.argv) > 7 else None
base = f"/Users/hari/paper/lamaria_data/training/{q}"
SEG = 30.0


def tum(p):
    d = np.loadtxt(p)
    return d[:, 0], d[:, 1:4]


def sim3(src, dst):   # Umeyama: dst ~ s R src + t
    ms, md = src.mean(0), dst.mean(0); S, D = src - ms, dst - md
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    W = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ W @ Vt
    s = (sig * np.diag(W)).sum() / (S ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


tg, pg = tum(f"/Users/hari/paper/lamaria_runs/{q}_gt.tum")
print(f"== {q}: per {SEG:.0f} s segment (GT): global-Sim3 error m | local scale excess %   [mono {tm} | stereo {ts}]")
rows = {}
for tag in (tm, ts):
    te, pe = tum(f"{sd}/f3p_{tag}.txt.first.tum")
    k = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1); k -= (te - tg[k - 1]) < (tg[k] - te)
    ok = np.abs(tg[k] - te) < 0.1; te, pe, g = te[ok], pe[ok], pg[k[ok]]
    s, R, t = sim3(pe, g); err = np.linalg.norm((s * pe @ R.T + t) - g, axis=1)
    print(f"  {tag}: global Sim3 ATE {np.sqrt((err ** 2).mean()):.3f}, scale {s:.4f}")
    for a in np.arange(te[0], te[-1], SEG):
        m = (te >= a) & (te < a + SEG)
        moved = m.sum() > 50 and np.linalg.norm(g[m].max(0) - g[m].min(0)) > 8
        rows.setdefault(round(a - te[0]), {})[tag] = (np.median(err[m]) if m.sum() else np.nan,
                                                        (1 / sim3(pe[m], g[m])[0] - 1) * 100 if moved else np.nan)
for a, r in sorted(rows.items()):
    print(f"  {a:4d}s " + " | ".join(f"{r.get(tag, (np.nan,) * 2)[0]:6.2f} {r.get(tag, (np.nan,) * 2)[1]:+5.1f}%" for tag in (tm, ts)))

# ---- GT-free: residuals of the stereo pass ----
cal = np.load(f"/Users/hari/paper/lamaria_code/maslam/{calf}")
Ks, Tbc = {}, {}
for c in (0, 1):   # as window_ba.py builds them
    y = yaml.safe_load(open(f"{base}/calib_cam{c}.yaml"))
    fx, fy, cx, cy = y["calibration"][:4]
    Ks[c] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    T = np.array(y["Tic"], float); Rd = cv2.Rodrigues(np.deg2rad(cal[1 + 3 * c: 4 + 3 * c]))[0]
    Tbc[c] = np.block([[Rd @ T[:3, :3], (Rd @ T[:3, 3])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
ax = np.cross([0, 0, 1.0], np.linalg.inv(np.linalg.inv(Tbc[0]) @ Tbc[1])[:3, 3]); ax /= np.linalg.norm(ax)


def toe_T(deg):
    return np.block([[cv2.Rodrigues(ax * np.radians(deg))[0], np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])


Tbc[1] = Tbc[1] @ toe_T(float(toe))
st = np.load(f"{sd}/f3p_{ts}.txt.states.npz"); kt = st["t"]
lm = np.load(f"{sd}/f3p_{ts}.txt.lms.npz"); obs, X = lm["obs"], lm["X"]
feats = pickle.load(open(f"{sd}/bzr_{tm.removeprefix('bzr')}.txt.sift1500c0.01.pkl", "rb"))
print(f"  image size from principal points: cam0 c=({Ks[0][0, 2]:.0f},{Ks[0][1, 2]:.0f}) f {Ks[0][0, 0]:.0f} | "
      f"cam1 c=({Ks[1][0, 2]:.0f},{Ks[1][1, 2]:.0f}) f {Ks[1][0, 0]:.0f}")
res, uv, z = np.zeros(len(obs)), np.zeros((len(obs), 2)), np.zeros(len(obs))
for i, (k, c, f) in enumerate(obs):
    Tb = Tbc[c] if c == 0 or sched is None else Tbc[1] @ toe_T(np.interp(kt[k] - kt[0], *sched))
    Tcw = np.linalg.inv(st["T"][k] @ Tb); pc = Tcw[:3, :3] @ X[i] + Tcw[:3, 3]
    uv[i] = feats[k][c]["qpts"][f]; z[i] = pc[2]
    res[i] = np.linalg.norm((Ks[c] @ pc)[:2] / pc[2] - uv[i])
_, lid = np.unique(X, axis=0, return_inverse=True); lid = lid.ravel()   # obs of one landmark share its X
key = lid * 10 ** 7 + obs[:, 0] * 2 + obs[:, 1]
kc, cnt = np.unique(key, return_counts=True)
bad = np.isin(lid, np.unique(kc[cnt > 1] // 10 ** 7))   # two features of one image in one landmark
kk = lid * 10 ** 6 + obs[:, 0]
both = np.intersect1d(kk[obs[:, 1] == 0], kk[obs[:, 1] == 1])
stl = np.isin(lid, np.unique(both // 10 ** 6))   # stereo landmarks
print(f"  landmarks {lid.max() + 1}, stereo {len(np.unique(lid[stl]))}, merged-in-one-image {len(np.unique(lid[bad]))}; "
      f"obs {len(obs)}")
for name, m in (("mono", ~stl), ("stereo", stl), ("merged", bad)):
    if m.sum():
        print(f"  {name:7s} obs {m.sum():6d} residual px median {np.median(res[m]):.2f} p90 {np.percentile(res[m], 90):.2f} "
              f">2px {np.mean(res[m] > 2) * 100:.1f}%  depth median {np.median(z[m]):.1f} m")
for c in (0, 1):
    m = stl & (obs[:, 1] == c)
    print(f"  cam{c} stereo obs column u percentiles 10/50/90: {np.percentile(uv[m, 0], [10, 50, 90]).round(0)} "
          f"(mono: {np.percentile(uv[~stl & (obs[:, 1] == c), 0], [10, 50, 90]).round(0)})")
    edges = np.percentile(uv[obs[:, 1] == c, 0], np.linspace(0, 100, 6))
    print(f"    by column quintile, median residual stereo / mono: " + "  ".join(
        f"{np.median(res[stl & (obs[:, 1] == c) & (uv[:, 0] >= lo) & (uv[:, 0] < hi)]):.2f}/"
        f"{np.median(res[~stl & (obs[:, 1] == c) & (uv[:, 0] >= lo) & (uv[:, 0] < hi)]):.2f}"
        for lo, hi in zip(edges[:-1], edges[1:])))
seg = ((kt[obs[:, 0]] - kt[0]) // SEG).astype(int)
print("  per segment: stereo share of obs %, stereo residual median px, mono residual median px")
print("  " + "  ".join(f"{s * SEG:.0f}s {stl[seg == s].mean() * 100:.0f}% {np.median(res[(seg == s) & stl]) if (stl & (seg == s)).any() else np.nan:.2f}/"
                       f"{np.median(res[(seg == s) & ~stl]):.2f}" for s in np.unique(seg)))
