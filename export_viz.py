"""Export Sim3-aligned trajectories (GT, frozen, fine-tuned) to JSON for the viz server."""
import json
import os

import numpy as np

P = os.path.expanduser("~/lamaria/phase1/table2")
D = os.path.expanduser("~/lamaria/data/training")
SEQS = ["R_01_easy","R_02_easy","R_03_easy","R_04_medium","R_05_medium","R_06_medium",
        "R_07_medium","R_08_hard","R_09_hard","R_10_hard","R_11_5cp","R_12_10cp","R_13_15cp"]

def load_traj(path):
    a = np.loadtxt(path)
    t = a[:, 0].copy()
    t = np.where(t > 1e7, t / 1e9, t)   # ns -> s (verified protocol)
    return t, a[:, 1:4]

def umeyama(src, dst):
    """Sim3 aligning src -> dst (both Nx3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / len(src)
    U, S, Vt = np.linalg.svd(cov)
    sgn = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        sgn[2, 2] = -1
    R = U @ sgn @ Vt
    var_s = (sc ** 2).sum() / len(src)
    s = np.trace(np.diag(S) @ sgn) / var_s
    tvec = mu_d - s * R @ mu_s
    return s, R, tvec

def associate(t_est, t_gt, max_dt=0.05):
    idx = np.searchsorted(t_gt, t_est)
    idx = np.clip(idx, 1, len(t_gt) - 1)
    left, right = t_gt[idx - 1], t_gt[idx]
    pick = np.where(np.abs(t_est - left) < np.abs(t_est - right), idx - 1, idx)
    ok = np.abs(t_gt[pick] - t_est) < max_dt
    return ok, pick

out = {}
for seq in SEQS:
    gt_t, gt_p = load_traj(f"{D}/{seq}/pgt.txt")
    entry = {"gt": gt_p[:: max(1, len(gt_p) // 3000)].round(2).tolist()}
    for label, fname in [("frozen", f"{P}/{seq}_odo.txt"), ("ft", f"{P}/{seq}_ft.txt"), ("kf2", f"{P}/{seq}_kf2.txt"), ("max", f"{P}/{seq}_max.txt"), ("vio", f"{P}/{seq}_viochain.txt"), ("isam", f"{P}/{seq}_isam.txt"), ("v4", f"{P}/{seq}_isam4.txt")]:
        if not os.path.exists(fname):
            continue
        et, ep = load_traj(fname)
        ok, pick = associate(et, gt_t)
        if ok.sum() < 10:
            continue
        s, R, tv = umeyama(ep[ok], gt_p[pick[ok]])
        aligned = (s * (R @ ep.T)).T + tv
        err = np.linalg.norm(aligned[ok] - gt_p[pick[ok]], axis=1)
        entry[label] = {"xyz": aligned.round(2).tolist(),
                        "rmse": round(float(np.sqrt((err ** 2).mean())), 2)}
    out[seq] = entry
    print(seq, {k: (v["rmse"] if isinstance(v, dict) else len(v)) for k, v in entry.items()}, flush=True)

json.dump(out, open(os.path.expanduser("~/lamaria/viz/traj_data.json"), "w"))
print("EXPORT_DONE")
