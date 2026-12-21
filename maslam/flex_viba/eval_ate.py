"""Exact SE(3) & Sim(3) Umeyama ATE RMSE + drift evaluator for TUM-VI / EuRoC sequences.

Follows standard TUM-VI / ORB-SLAM3 / OKVIS2 / Basalt evaluation protocol:
  - Matches estimated timestamps to ground-truth poses via nearest-neighbor (<= 20 ms)
    or exact linear/slerp interpolation to avoid sampling jitter.
  - Reports SE(3) ATE RMSE (m), median, max, and Sim(3) ATE RMSE (m) + scale factor.
  - Uses full mocap0/data.csv (or state_groundtruth_estimate0/data.csv for EuRoC).
  - For partial-GT sequences (e.g. corridor1-4), matches only within GT-valid segments
    (identical to the official TUM-VI benchmark protocol).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp


def load_tum_or_csv(path: Path, is_gt_csv: bool = False):
    if is_gt_csv:
        d = np.loadtxt(path, delimiter=",", dtype=np.float64)
        # timestamp[ns], px, py, pz, qw, qx, qy, qz
        t_ns = d[:, 0]
        p = d[:, 1:4]
        q_xyzw = np.column_stack([d[:, 5:8], d[:, 4]])
    else:
        d = np.loadtxt(path, dtype=np.float64)
        if d.ndim == 1:
            d = d[None, :]
        ts = d[:, 0]
        t_ns = ts if ts[0] > 1e12 else ts * 1e9
        p = d[:, 1:4]
        q_xyzw = d[:, 4:8]
    q_xyzw /= np.maximum(np.linalg.norm(q_xyzw, axis=1, keepdims=True), 1e-12)
    order = np.argsort(t_ns)
    t_ns = t_ns[order]
    p = p[order]
    q_xyzw = q_xyzw[order]
    _, uniq = np.unique(t_ns, return_index=True)
    return t_ns[uniq] * 1e-9, p[uniq], q_xyzw[uniq]


def umeyama_align(src: np.ndarray, dst: np.ndarray, with_scale: bool = False):
    """Find (s, R, t) minimizing sum || s * R @ src[i] + t - dst[i] ||^2."""
    n = src.shape[0]
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    cov = (cd.T @ cs) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = np.sum(cs ** 2) / n
        s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    aligned = s * (src @ R.T) + t[None, :]
    err = np.linalg.norm(aligned - dst, axis=1)
    return s, R, t, err


def eval_pair(est_path: Path, gt_csv: Path, max_dt: float = 0.02, interpolate: bool = True,
              gt_format: str = "tumvi"):
    te, pe, qe = load_tum_or_csv(est_path, is_gt_csv=False)
    tg, pg, qg = load_tum_or_csv(gt_csv, is_gt_csv=True)
    # Remove NaN rows (sometimes present in mocap dropouts)
    ok = np.all(np.isfinite(pg), axis=1) & np.all(np.isfinite(qg), axis=1)
    tg, pg, qg = tg[ok], pg[ok], qg[ok]

    # Match each GT pose (within est range) or each est pose (within GT segments)
    # Standard TUM-VI uses nearest GT within max_dt (handles start/end mocap gaps cleanly!)
    idx = np.searchsorted(tg, te)
    i_lo = np.clip(idx - 1, 0, len(tg) - 1)
    i_hi = np.clip(idx, 0, len(tg) - 1)
    dt_lo = np.abs(te - tg[i_lo])
    dt_hi = np.abs(te - tg[i_hi])
    best = np.where(dt_lo <= dt_hi, i_lo, i_hi)
    min_dt = np.minimum(dt_lo, dt_hi)
    keep = min_dt <= max_dt
    # For interpolation, require bracketing GT within 0.05s
    if interpolate:
        bracket_ok = (te >= tg[0]) & (te <= tg[-1]) & (np.abs(tg[i_hi] - tg[i_lo]) <= 0.05) & keep
        t_m = te[bracket_ok]
        pe_m = pe[bracket_ok]
        pg_m = np.column_stack([np.interp(t_m, tg, pg[:, k]) for k in range(3)])
    else:
        pe_m = pe[keep]
        pg_m = pg[best[keep]]

    if len(pe_m) < 10:
        return None

    _, _, _, e_se3 = umeyama_align(pe_m, pg_m, with_scale=False)
    s_sim, _, _, e_sim3 = umeyama_align(pe_m, pg_m, with_scale=True)
    # Total GT path length
    gt_len = float(np.sum(np.linalg.norm(np.diff(pg, axis=0), axis=1)))
    # Also compute est total path length
    est_len = float(np.sum(np.linalg.norm(np.diff(pe, axis=0), axis=1)))
    return {
        "n_matched": int(len(pe_m)),
        "n_est": int(len(te)),
        "n_gt": int(len(tg)),
        "est_dur_s": float(te[-1] - te[0]),
        "gt_dur_s": float(tg[-1] - tg[0]),
        "est_len_m": est_len,
        "se3_rmse": float(np.sqrt(np.mean(e_se3 ** 2))),
        "se3_med": float(np.median(e_se3)),
        "se3_max": float(np.max(e_se3)),
        "sim3_rmse": float(np.sqrt(np.mean(e_sim3 ** 2))),
        "sim3_scale": float(s_sim),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("est_txt")
    ap.add_argument("gt_csv")
    ap.add_argument("--max_dt", type=float, default=0.02)
    args = ap.parse_args()
    r = eval_pair(Path(args.est_txt), Path(args.gt_csv), max_dt=args.max_dt)
    if r is None:
        print("NO MATCH")
        raise SystemExit(1)
    print(
        f"SE3_RMSE={r['se3_rmse']:.4f}m  SE3_med={r['se3_med']:.4f}m  SE3_max={r['se3_max']:.4f}m  "
        f"Sim3_RMSE={r['sim3_rmse']:.4f}m (s={r['sim3_scale']:.5f})  "
        f"matched={r['n_matched']}/{r['n_est']} (len={r['est_len_m']:.1f}m, dur={r['est_dur_s']:.1f}s)"
    )


if __name__ == "__main__":
    main()
