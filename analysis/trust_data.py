"""Training data for a learned local->global trust policy: per keyframe, how wrong v4's relative motion is (vs GT) and
what the estimator could observe about it at the time (no GT in the features).

Label: v4's error on the motion between keyframes k-1 and k (0.5 s), as the RMS over the 11 links centred on k
(the drift that hurts the global stage is slow, so a smoothed error is the useful target); NaN where GT is
missing, every keyframe keeps its features (they need no GT) so a model can predict for it: translation (m) and
rotation (deg). Features: v4's own per-frame diagnostics (.framediag) over the interval, IMU excitation, and how many
SIFT features / matched tracks the keyframe has (what the global stage will be able to see there).
usage: python trust_data.py <run>.txt <seq> [<run>.txt <seq> ...] --out trust.npz
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ap = argparse.ArgumentParser()
ap.add_argument("pairs", nargs="+", help="alternating <run>.txt <seq>")
ap.add_argument("--out", required=True)
ap.add_argument("--data_root", default=str(Path.home() / "paper/lamaria_data/training"))
ap.add_argument("--runs", default=str(Path.home() / "paper/lamaria_runs"))
a = ap.parse_args()
FEATS = ["speed", "factors", "seen_active", "n_act", "obs", "active", "static", "move_m", "move_deg",
         "gyro", "acc_std", "sift", "tracks", "tracks_long"]


def rel_err(Ta, Tb, Ga, Gb):
    E = np.linalg.inv(np.linalg.inv(Ga) @ Gb) @ (np.linalg.inv(Ta) @ Tb)
    return np.linalg.norm(E[:3, 3]), np.degrees(np.linalg.norm(Rotation.from_matrix(E[:3, :3]).as_rotvec()))


X_all, Y_all, G_all, K_all = [], [], [], []
for run, seq in zip(a.pairs[::2], a.pairs[1::2]):
    kfs = pickle.load(open(run + ".loopdb.pkl", "rb"))["kfs"]
    kt = np.array([k["t"] for k in kfs])
    fd_path = run + ".framediag" if Path(run + ".framediag").exists() else run + ".seg0.framediag"
    fd = np.loadtxt(fd_path)
    imu = np.loadtxt(f"{a.data_root}/{seq}/imu_rect.txt")
    sift = pickle.load(open(run + ".sift1500c0.01.pkl", "rb"))
    tracks = pickle.load(open(next(Path(run).parent.glob(Path(run).name + ".sift1500c0.01m3.tracks1_2_3_4_6_8_12_16_24_32_48_64_96_128_192_256.r.pkl")), "rb"))[0]
    n_tr, n_long = np.zeros(len(kfs)), np.zeros(len(kfs))
    for tr in tracks:
        ks_ = {o[0] for o in tr}
        for k in ks_:
            n_tr[k] += 1
            n_long[k] += len(ks_) >= 8
    g = np.loadtxt(f"{a.runs}/{seq}_gt.tum")
    ok = (kt >= g[0, 0]) & (kt <= g[-1, 0])
    slerp = Slerp(g[:, 0], Rotation.from_quat(g[:, 4:8]))
    G = np.tile(np.eye(4), (len(kt), 1, 1))
    G[ok, :3, :3] = slerp(kt[ok]).as_matrix()
    G[ok, :3, 3] = np.column_stack([np.interp(kt[ok], g[:, 0], g[:, c]) for c in (1, 2, 3)])
    step = np.full((len(kfs), 2), np.nan)
    for k in range(1, len(kfs)):
        if ok[k] and ok[k - 1] and kt[k] - kt[k - 1] < 0.8:
            step[k] = rel_err(kfs[k - 1]["T"], kfs[k]["T"], G[k - 1], G[k])
    rows = []
    for k in range(1, len(kfs)):
        s = step[max(k - 5, 1):k + 6]
        m = (fd[:, 0] > kt[k - 1]) & (fd[:, 0] <= kt[k])
        mi = (imu[:, 0] > kt[k - 1]) & (imu[:, 0] <= kt[k])
        if m.sum() == 0 or mi.sum() < 10:
            continue
        f = fd[m]
        x = [f[:, 1].mean(), f[:, 2].mean(), f[:, 3].mean(), f[:, 4].mean(), f[:, 5].mean(), f[:, 6].mean(), f[:, 7].mean(),
             f[:, -2].mean(), f[:, -1].mean(), np.linalg.norm(imu[mi, 1:4], axis=1).mean(), imu[mi, 4:7].std(0).sum(),
             len(sift[k][0]["qpts"]) + len(sift[k][1]["qpts"]), n_tr[k], n_long[k]]
        y = np.sqrt((s ** 2).mean(0)) if len(s) == 11 and not np.isnan(s).any() else np.full(2, np.nan)
        rows.append((x, y, k))
    X_all += [r[0] for r in rows]; Y_all += [r[1] for r in rows]; G_all += [seq] * len(rows); K_all += [r[2] for r in rows]
    lab = np.array([r[1] for r in rows]); lab = lab[~np.isnan(lab[:, 0])]
    print(f"{seq}: {len(rows)} keyframes ({len(lab)} labelled); median step error {np.median(lab[:, 0]) * 1e3:.1f} mm, "
          f"{np.median(lab[:, 1]):.3f} deg", flush=True)
np.savez(a.out, X=np.array(X_all), Y=np.array(Y_all), seq=np.array(G_all), k=np.array(K_all), feats=np.array(FEATS))
print(f"wrote {a.out}: {len(X_all)} rows x {len(FEATS)} features")
